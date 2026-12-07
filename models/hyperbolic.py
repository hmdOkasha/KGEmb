"""Hyperbolic Knowledge Graph embedding models where all parameters are defined in tangent spaces."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.base import KGModel
from utils.euclidean import givens_rotations, givens_reflection
from utils.hyperbolic import mobius_add, expmap0, project, hyp_distance_multi_c

HYP_MODELS = ["RotH", "RefH", "AttH", "MurH", "MurHFull"]


class BaseH(KGModel):
    """Trainable curvature for each relationship."""

    def __init__(self, args):
        super(BaseH, self).__init__(args.sizes, args.rank, args.dropout, args.gamma, args.dtype, args.bias,
                                    args.init_size)
        self.entity.weight.data = self.init_size * torch.randn((self.sizes[0], self.rank), dtype=self.data_type)
        self.rel.weight.data = self.init_size * torch.randn((self.sizes[1], 2 * self.rank), dtype=self.data_type)
        self.rel_diag = nn.Embedding(self.sizes[1], self.rank)
        self.rel_diag.weight.data = 2 * torch.rand((self.sizes[1], self.rank), dtype=self.data_type) - 1.0
        self.multi_c = args.multi_c
        if self.multi_c:
            c_init = torch.ones((self.sizes[1], 1), dtype=self.data_type)
        else:
            c_init = torch.ones((1, 1), dtype=self.data_type)
        self.c = nn.Parameter(c_init, requires_grad=True)

    def get_rhs(self, queries, eval_mode):
        """Get embeddings and biases of target entities."""
        if eval_mode:
            return self.entity.weight, self.bt.weight
        else:
            return self.entity(queries[:, 2]), self.bt(queries[:, 2])

    def similarity_score(self, lhs_e, rhs_e, eval_mode):
        """Compute similarity scores or queries against targets in embedding space."""
        lhs_e, c = lhs_e
        return - hyp_distance_multi_c(lhs_e, rhs_e, c, eval_mode) ** 2


class RotH(BaseH):
    """Hyperbolic 2x2 Givens rotations"""

    def get_queries(self, queries):
        """Compute embedding and biases of queries."""
        c = F.softplus(self.c[queries[:, 1]])
        head = expmap0(self.entity(queries[:, 0]), c)
        rel1, rel2 = torch.chunk(self.rel(queries[:, 1]), 2, dim=1)
        rel1 = expmap0(rel1, c)
        rel2 = expmap0(rel2, c)
        lhs = project(mobius_add(head, rel1, c), c)
        res1 = givens_rotations(self.rel_diag(queries[:, 1]), lhs)
        res2 = mobius_add(res1, rel2, c)
        return (res2, c), self.bh(queries[:, 0])


class RefH(BaseH):
    """Hyperbolic 2x2 Givens reflections"""

    def get_queries(self, queries):
        """Compute embedding and biases of queries."""
        c = F.softplus(self.c[queries[:, 1]])
        rel, _ = torch.chunk(self.rel(queries[:, 1]), 2, dim=1)
        rel = expmap0(rel, c)
        lhs = givens_reflection(self.rel_diag(queries[:, 1]), self.entity(queries[:, 0]))
        lhs = expmap0(lhs, c)
        res = project(mobius_add(lhs, rel, c), c)
        return (res, c), self.bh(queries[:, 0])


class AttH(BaseH):
    """Hyperbolic attention model combining translations, reflections and rotations"""

    def __init__(self, args):
        super(AttH, self).__init__(args)
        self.rel_diag = nn.Embedding(self.sizes[1], 2 * self.rank)
        self.rel_diag.weight.data = 2 * torch.rand((self.sizes[1], 2 * self.rank), dtype=self.data_type) - 1.0
        self.context_vec = nn.Embedding(self.sizes[1], self.rank)
        self.context_vec.weight.data = self.init_size * torch.randn((self.sizes[1], self.rank), dtype=self.data_type)
        self.act = nn.Softmax(dim=1)
        if args.dtype == "double":
            self.scale = torch.Tensor([1. / np.sqrt(self.rank)]).double().cuda()
        else:
            self.scale = torch.Tensor([1. / np.sqrt(self.rank)]).cuda()

    def get_queries(self, queries):
        """Compute embedding and biases of queries."""
        c = F.softplus(self.c[queries[:, 1]])
        head = self.entity(queries[:, 0])
        rot_mat, ref_mat = torch.chunk(self.rel_diag(queries[:, 1]), 2, dim=1)
        rot_q = givens_rotations(rot_mat, head).view((-1, 1, self.rank))
        ref_q = givens_reflection(ref_mat, head).view((-1, 1, self.rank))
        cands = torch.cat([ref_q, rot_q], dim=1)
        context_vec = self.context_vec(queries[:, 1]).view((-1, 1, self.rank))
        att_weights = torch.sum(context_vec * cands * self.scale, dim=-1, keepdim=True)
        att_weights = self.act(att_weights)
        att_q = torch.sum(att_weights * cands, dim=1)
        lhs = expmap0(att_q, c)
        rel, _ = torch.chunk(self.rel(queries[:, 1]), 2, dim=1)
        rel = expmap0(rel, c)
        res = project(mobius_add(lhs, rel, c), c)
        return (res, c), self.bh(queries[:, 0])

    
class MurH(BaseH):
    """Hyperbolic MurE-style model.

    tail_query = M_r * log_0(head) 

    Entity embeddings in this file are already stored as tangent vectors
    at the origin (see module docstring), so self.entity(head) IS
    log_0(head) already. The only work left is the per-relation diagonal
    "Matrix" multiply, then a single exp_0 to land on the manifold.
    """

    def get_queries(self, queries):
        # Calculate the curvature of each of the relations and apply a log(1 + e^(x)) smoothing function to it
        c = F.softplus(self.c[queries[:, 1]])
        # Get the embeddings of the relations
        rel_mat = self.rel_diag(queries[:, 1])
        # Get the head embeddings already in the tangent space
        head = self.entity(queries[:, 0])
        # Apply the multiplication and move it back to the hyperbolic space using exponential mapping
        res = expmap0(rel_mat * head, c)
        # Return the result
        return (res, c), self.bh(queries[:, 0])
    
    
    
class MurHFull(BaseH):
    """Hyperbolic MurE-style model with a full (dense) relation matrix.

    tail_query = exp_0( M_r @ log_0(head) )

    Unlike MurH, which uses a per-relation diagonal matrix (elementwise
    multiply), this version learns a full rank x rank matrix per relation
    and applies it via genuine matrix-vector multiplication.
    """

    def __init__(self, args):
        super(MurHFull, self).__init__(args)
        # Overwrite the diagonal matrix with a full rank matrix and flatten it
        self.rel_diag = nn.Embedding(self.sizes[1], self.rank * self.rank)
        # Initialize the relation matrix with an identity matrix plus some noise so it can learn and adapt better
        identity = torch.eye(self.rank, dtype=self.data_type).reshape(1, self.rank * self.rank)
        noise = self.init_size * torch.randn((self.sizes[1], self.rank * self.rank), dtype=self.data_type)
        self.rel_diag.weight.data = identity + noise

    def get_queries(self, queries):
        c = F.softplus(self.c[queries[:, 1]])
        # Look up each relation's flattened matrix and reshape it back into a proper (batch_size, rank, rank) matrix.
        rel_mat = self.rel_diag(queries[:, 1]).view(-1, self.rank, self.rank)
        head = self.entity(queries[:, 0])
        # Apply torch batch matrix miltiplcation between the relation matrix and the head entities
        # unsqueeze to add a new dimension for multiplication and then remove it again
        transformed = torch.bmm(rel_mat, head.unsqueeze(-1)).squeeze(-1)
        # Project to hyperbolic space
        res = expmap0(transformed, c)
        return (res, c), self.bh(queries[:, 0])
    
    
    
    class TestH(BaseH):
        def get_queries(self, queries):
            c = F.softplus(self.c[queries[:, 1]])
            rel = self.rel_diag(queries[:, 1])
            head = self.entity(queries[:, 0])
            res = expmap0(head * rel, c)
            projected_res = project(res, c)
            return (projected_res, c), self.bh(queries[:, 0])