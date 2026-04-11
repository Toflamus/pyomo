# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

from collections import namedtuple
import itertools as it
from pyomo.common.errors import InfeasibleConstraintException
from pyomo.contrib.fbbt.fbbt import fbbt

from pyomo.contrib.gdpopt.algorithm_base_class import _GDPoptAlgorithm
from pyomo.contrib.gdpopt.solve_subproblem import configure_and_call_solver
from pyomo.contrib.gdpopt.util import SuppressInfeasibleWarning, get_main_elapsed_time
from pyomo.core import (
    Constraint,
    Var,
    minimize,
    maximize,
    TransformationFactory,
    Objective,
    value,
)
from pyomo.core.base import ComponentUID
from pyomo.core.expr.visitor import polynomial_degree
from pyomo.opt import TerminationCondition as tc
from pyomo.core.expr.logical_expr import (
    ExactlyExpression,
    ImplicationExpression,
    EquivalenceExpression,
    NotExpression,
    AndExpression,
    AtMostExpression,
    AtLeastExpression,
)
from pyomo.core.base.boolean_var import BooleanVar
from pyomo.core.base.var import VarList
from pyomo.core import Binary as pyo_Binary
from pyomo.common.modeling import unique_component_name
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_boolean_variable_lists,
    add_disjunct_list,
    add_transformed_boolean_variable_list,
)

from pyomo.contrib.gdpopt.discrete_search_enums import DirectionNorm, SearchPhase


def _fast_linearize_logical_constraints(model):
    """Pre-process LogicalConstraints by converting common patterns directly
    to linear constraints, avoiding the expensive sympy CNF path in
    ``core.logical_to_linear``.

    Recognized patterns (where A, B, ... are BooleanVarData literals):
      - A.implies(B)                 -> A_bin <= B_bin
      - A.implies(NOT B)             -> A_bin + B_bin <= 1
      - NOT A                        -> A_bin == 0
      - A.equivalent_to(B)           -> A_bin == B_bin
      - land(A...).implies(B)        -> sum(A_bin) - (n-1) <= B_bin
      - land(A...).implies(NOT B)    -> sum(A_bin) + B_bin <= n
      - A.implies(land(B...))        -> A_bin <= B_i for each B_i
      - exactly(1, [B1..Bn])         -> sum(B_i_bin) == 1
      - atmost(1, [B1..Bn])          -> sum(B_i_bin) <= 1

    Unrecognized patterns are left as-is for ``logical_to_linear`` to handle.
    Returns the number of constraints fast-linearized.
    """
    from pyomo.core.base.logical_constraint import LogicalConstraint
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.core import Binary, ConstraintList

    def _ensure_binary(boolvar, binvar_lists):
        """Ensure a BooleanVar has an associated binary variable."""
        if boolvar.get_associated_binary() is not None:
            return boolvar.get_associated_binary()
        parent = boolvar.parent_component()
        vl = binvar_lists.get(id(parent))
        if vl is None:
            parent_block = boolvar.parent_block()
            vl_name = unique_component_name(parent_block, parent.local_name + '_asbinary')
            vl = VarList(domain=Binary)
            setattr(parent_block, vl_name, vl)
            binvar_lists[id(parent)] = vl
        new_bin = vl.add()
        boolvar.associate_binary_var(new_bin)
        if boolvar.value is not None:
            new_bin.value = int(boolvar.value)
        if boolvar.fixed:
            new_bin.fix()
        return new_bin

    def _get_bin(bv, binvar_lists):
        if not (hasattr(bv, 'ctype') and bv.ctype is BooleanVar):
            return None
        return _ensure_binary(bv, binvar_lists)

    def _is_lit(e):
        return hasattr(e, 'ctype') and e.ctype is BooleanVar

    def _is_not_lit(e):
        return isinstance(e, NotExpression) and _is_lit(e.args[0])

    def _is_and_of_lits(e):
        return isinstance(e, AndExpression) and all(_is_lit(a) for a in e.args)

    def _is_or_of_lits(e):
        from pyomo.core.expr.logical_expr import OrExpression
        return isinstance(e, OrExpression) and all(_is_lit(a) for a in e.args)

    def _is_or_of_simple(e):
        """OR where each arg is a literal or NOT(literal)."""
        from pyomo.core.expr.logical_expr import OrExpression
        if not isinstance(e, OrExpression):
            return False
        return all(_is_lit(a) or _is_not_lit(a) for a in e.args)

    def _is_exactly_of_lits(e):
        if not isinstance(e, ExactlyExpression):
            return False
        return all(_is_lit(a) for a in e.args[1:])

    def _is_atmost_of_lits(e):
        if not isinstance(e, AtMostExpression):
            return False
        return all(_is_lit(a) for a in e.args[1:])

    # Collect all logical constraints
    lc_list = []
    for comp in model.component_objects(LogicalConstraint, active=True):
        for idx in comp:
            lc_list.append(comp[idx])

    if not lc_list:
        return 0

    # Create a ConstraintList for fast-linearized constraints
    cl_name = unique_component_name(model, '_gdpopt_fast_linear')
    cl = ConstraintList()
    setattr(model, cl_name, cl)

    binvar_lists = {}  # cache for VarLists
    count = 0

    for lc in lc_list:
        expr = lc.body
        linears = None

        # First ensure all BooleanVars in this constraint have binary vars
        for bv in identify_variables(expr):
            if hasattr(bv, 'ctype') and bv.ctype is BooleanVar:
                _ensure_binary(bv, binvar_lists)

        if isinstance(expr, ImplicationExpression):
            lhs, rhs = expr.args

            if _is_lit(lhs) and _is_lit(rhs):
                a, b = _get_bin(lhs, binvar_lists), _get_bin(rhs, binvar_lists)
                linears = [a <= b]

            elif _is_lit(lhs) and _is_not_lit(rhs):
                a = _get_bin(lhs, binvar_lists)
                b = _get_bin(rhs.args[0], binvar_lists)
                linears = [a + b <= 1]

            elif _is_and_of_lits(lhs) and _is_lit(rhs):
                bins_l = [_get_bin(a, binvar_lists) for a in lhs.args]
                b = _get_bin(rhs, binvar_lists)
                n = len(bins_l)
                linears = [sum(bins_l) - (n - 1) <= b]

            elif _is_and_of_lits(lhs) and _is_not_lit(rhs):
                bins_l = [_get_bin(a, binvar_lists) for a in lhs.args]
                b = _get_bin(rhs.args[0], binvar_lists)
                n = len(bins_l)
                linears = [sum(bins_l) + b <= n]

            elif _is_lit(lhs) and _is_and_of_lits(rhs):
                a = _get_bin(lhs, binvar_lists)
                linears = [a <= _get_bin(b, binvar_lists) for b in rhs.args]

            # NOT(A).implies(NOT(B)) -> B_bin <= A_bin (contrapositive)
            elif _is_not_lit(lhs) and _is_not_lit(rhs):
                a = _get_bin(lhs.args[0], binvar_lists)
                b = _get_bin(rhs.args[0], binvar_lists)
                linears = [b <= a]

            # NOT(A).implies(B) -> (1 - A_bin) implies B -> 1 - A <= B
            elif _is_not_lit(lhs) and _is_lit(rhs):
                a = _get_bin(lhs.args[0], binvar_lists)
                b = _get_bin(rhs, binvar_lists)
                linears = [1 - a <= b]

            # A.implies(or(B...)) -> A_bin <= sum(B_i_bin)
            elif _is_lit(lhs) and _is_or_of_lits(rhs):
                a = _get_bin(lhs, binvar_lists)
                bins_r = [_get_bin(b, binvar_lists) for b in rhs.args]
                linears = [a <= sum(bins_r)]

            # A.implies(exactly(1, [B...])) -> sum(B_i) >= A and sum(B_i) <= 1+(n-1)(1-A)
            elif _is_lit(lhs) and _is_exactly_of_lits(rhs):
                a = _get_bin(lhs, binvar_lists)
                n_val = int(rhs.args[0])
                bins_r = [_get_bin(b, binvar_lists) for b in rhs.args[1:]]
                n_items = len(bins_r)
                linears = [
                    sum(bins_r) >= n_val * a,
                    sum(bins_r) <= n_val + (n_items - n_val) * (1 - a),
                ]

            # land(A...).implies(or(B...)) -> sum(A_i) - (n-1) <= sum(B_j)
            elif _is_and_of_lits(lhs) and _is_or_of_lits(rhs):
                bins_l = [_get_bin(a, binvar_lists) for a in lhs.args]
                bins_r = [_get_bin(b, binvar_lists) for b in rhs.args]
                n = len(bins_l)
                linears = [sum(bins_l) - (n - 1) <= sum(bins_r)]

            # land(A...).implies(exactly(1, [B...])) -> big-M linearization
            elif _is_and_of_lits(lhs) and _is_exactly_of_lits(rhs):
                bins_l = [_get_bin(a, binvar_lists) for a in lhs.args]
                n_val = int(rhs.args[0])
                bins_r = [_get_bin(b, binvar_lists) for b in rhs.args[1:]]
                n_lhs = len(bins_l)
                n_rhs = len(bins_r)
                # M = n_lhs: if not all lhs true, constraint is relaxed
                # all_true indicator: sum(bins_l) >= n_lhs iff all true
                linears = [
                    sum(bins_r) >= n_val - (n_rhs) * (n_lhs - sum(bins_l)),
                    sum(bins_r) <= n_val + (n_rhs - n_val) * (n_lhs - sum(bins_l)),
                ]

            # land(A...).implies(atmost(1, [B...]))
            elif _is_and_of_lits(lhs) and _is_atmost_of_lits(rhs):
                bins_l = [_get_bin(a, binvar_lists) for a in lhs.args]
                n_val = int(rhs.args[0])
                bins_r = [_get_bin(b, binvar_lists) for b in rhs.args[1:]]
                n_lhs = len(bins_l)
                n_rhs = len(bins_r)
                linears = [
                    sum(bins_r) <= n_val + (n_rhs - n_val) * (n_lhs - sum(bins_l)),
                ]

            # A.implies(or(and(B1,C1), ...)) — OR of AND-of-literals
            # Requires auxiliary binary vars: z_j = B_j ∧ C_j, then A ≤ sum(z_j)
            elif (_is_lit(lhs) or _is_and_of_lits(lhs)):
                from pyomo.core.expr.logical_expr import OrExpression as _OrExpr
                if isinstance(rhs, _OrExpr) and all(
                    _is_and_of_lits(a) or _is_lit(a) for a in rhs.args
                ):
                    # Create auxiliary VarList if needed
                    if not hasattr(model, '_gdpopt_fast_aux_vars'):
                        model._gdpopt_fast_aux_vars = VarList(domain=pyo_Binary)
                    aux_vl = model._gdpopt_fast_aux_vars

                    z_vars = []
                    linears = []
                    for ra in rhs.args:
                        if _is_lit(ra):
                            z_vars.append(_get_bin(ra, binvar_lists))
                        elif _is_and_of_lits(ra):
                            ra_bins = [_get_bin(a, binvar_lists) for a in ra.args]
                            z = aux_vl.add()
                            for rb in ra_bins:
                                linears.append(z <= rb)
                            linears.append(z >= sum(ra_bins) - (len(ra_bins) - 1))
                            z_vars.append(z)

                    # lhs implies at least one z is true
                    if _is_lit(lhs):
                        linears.append(_get_bin(lhs, binvar_lists) <= sum(z_vars))
                    elif _is_and_of_lits(lhs):
                        lhs_bins = [_get_bin(a, binvar_lists) for a in lhs.args]
                        linears.append(
                            sum(lhs_bins) - (len(lhs_bins) - 1) <= sum(z_vars)
                        )

            # or_of_simple(lhs).implies(lit or not_lit rhs)
            # lor(±A1,...,±An).implies(B) — each clause of lhs implies B
            elif _is_or_of_simple(lhs) and (_is_lit(rhs) or _is_not_lit(rhs)):
                b = _get_bin(rhs.args[0], binvar_lists) if _is_not_lit(rhs) \
                    else _get_bin(rhs, binvar_lists)
                b_neg = _is_not_lit(rhs)
                linears = []
                for arg in lhs.args:
                    if _is_lit(arg):
                        a = _get_bin(arg, binvar_lists)
                        if b_neg:
                            linears.append(a + b <= 1)  # a implies NOT b
                        else:
                            linears.append(a <= b)       # a implies b
                    elif _is_not_lit(arg):
                        a = _get_bin(arg.args[0], binvar_lists)
                        if b_neg:
                            linears.append(b <= a)       # NOT a implies NOT b = b implies a
                        else:
                            linears.append(1 - a <= b)   # NOT a implies b

            # or_of_simple.implies(or_of_simple)
            # Each term in lhs implies rhs disjunction
            elif _is_or_of_simple(lhs) and _is_or_of_simple(rhs):
                linears = []
                # For each lhs literal: lit_lhs => or(rhs)
                # lit_lhs_bin <= sum(rhs_pos_bins) + sum(1 - rhs_neg_bins)
                rhs_sum_parts = []
                for ra in rhs.args:
                    if _is_lit(ra):
                        rhs_sum_parts.append(_get_bin(ra, binvar_lists))
                    elif _is_not_lit(ra):
                        rhs_sum_parts.append(1 - _get_bin(ra.args[0], binvar_lists))
                rhs_sum = sum(rhs_sum_parts)
                for la in lhs.args:
                    if _is_lit(la):
                        linears.append(_get_bin(la, binvar_lists) <= rhs_sum)
                    elif _is_not_lit(la):
                        linears.append(1 - _get_bin(la.args[0], binvar_lists) <= rhs_sum)

        elif isinstance(expr, EquivalenceExpression):
            lhs, rhs = expr.args
            if _is_lit(lhs) and _is_lit(rhs):
                a, b = _get_bin(lhs, binvar_lists), _get_bin(rhs, binvar_lists)
                linears = [a == b]

            # NOT(A).equivalent_to(B) -> A_bin + B_bin == 1
            elif _is_not_lit(lhs) and _is_lit(rhs):
                a = _get_bin(lhs.args[0], binvar_lists)
                b = _get_bin(rhs, binvar_lists)
                linears = [a + b == 1]

            elif _is_lit(lhs) and _is_not_lit(rhs):
                a = _get_bin(lhs, binvar_lists)
                b = _get_bin(rhs.args[0], binvar_lists)
                linears = [a + b == 1]

        elif isinstance(expr, NotExpression):
            child = expr.args[0]
            if _is_lit(child):
                b = _get_bin(child, binvar_lists)
                linears = [b == 0]

        elif isinstance(expr, ExactlyExpression):
            n_val = int(expr.args[0])
            bvs = expr.args[1:]
            if all(_is_lit(bv) for bv in bvs):
                bins = [_get_bin(bv, binvar_lists) for bv in bvs]
                linears = [sum(bins) == n_val]

        elif isinstance(expr, AtMostExpression):
            n_val = int(expr.args[0])
            bvs = expr.args[1:]
            if all(_is_lit(bv) for bv in bvs):
                bins = [_get_bin(bv, binvar_lists) for bv in bvs]
                linears = [sum(bins) <= n_val]

        elif isinstance(expr, AtLeastExpression):
            n_val = int(expr.args[0])
            bvs = expr.args[1:]
            if all(_is_lit(bv) for bv in bvs):
                bins = [_get_bin(bv, binvar_lists) for bv in bvs]
                linears = [sum(bins) >= n_val]

        if linears is not None:
            for lin in linears:
                cl.add(expr=lin)
            lc.deactivate()
            count += 1

    return count


class DiscreteDataManager:
    """Manage explored points in a discrete search space.

    The manager stores per-point metadata (feasibility, objective, provenance)
    using only built-in Python containers.

    Attributes
    ----------
    point_info : dict[tuple[int, ...], dict[str, object]]
        Mapping from an external-variable point to a metadata dictionary.
    external_var_info_list : list
        External variable descriptors (e.g., bounds) used for point validation.
    solution_cache : dict[tuple[int, ...], dict[str, dict[str, object]]]
        Optional cached variable values for previously evaluated points.
        The payload is a dict (e.g., ``{"algebraic": {...}, "boolean": {...}}``)
        whose inner keys are stable component identifiers (``ComponentUID``
        string representations).
    """

    def __init__(self, external_var_info_list=None):
        """Create a new data manager.

        Parameters
        ----------
        external_var_info_list : list, optional
            External variable descriptors (e.g., a list of ``ExternalVarInfo``)
            used to validate candidate points.
        """
        self.point_info: dict[tuple[int, ...], dict[str, object]] = {}
        self.external_var_info_list = external_var_info_list
        # Optional per-point solution cache. Keys are points in the external
        # variable space; values are dicts mapping stable component UIDs
        # (strings) to cached values. This is used by discrete algorithms to
        # avoid re-solving previously evaluated points when updating the
        # incumbent solution.
        self.solution_cache: dict[tuple[int, ...], dict[str, dict[str, object]]] = {}

    def store_solution(self, point: tuple[int, ...], solution):
        """Store a cached solution payload for an external-variable point.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.
        solution : dict
            Solution payload.

            Expected format is a dict containing (some or all of) the keys:

            - ``"algebraic"``: mapping from ``str(ComponentUID(var))`` to a
              numeric value
            - ``"boolean"``: mapping from ``str(ComponentUID(var))`` to a bool
              (or a numeric 0/1)

        Notes
        -----
        This cache is intentionally independent from Pyomo's ``SolverResults``
        solution objects. GDPopt meta-solvers frequently return empty
        ``results.solution`` containers, so caching provides a lightweight
        way to recover a best-known assignment for transfer to the original
        model.
        """
        self.solution_cache[tuple(point)] = solution

    def get_solution(self, point: tuple[int, ...]):
        """Return cached solution payload for a point, if present.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.

        Returns
        -------
        dict or None
            The cached payload for ``point``, or ``None`` if no cache entry
            exists.
        """
        return self.solution_cache.get(tuple(point))

    def set_external_info(self, external_var_info_list):
        """Set bounds/structure information for external variables.

        Parameters
        ----------
        external_var_info_list : list
            External variable descriptors (e.g., a list of ``ExternalVarInfo``).
        """
        self.external_var_info_list = external_var_info_list

    def add(
        self,
        point: tuple[int, ...],
        feasible: bool,
        objective: float,
        source: str,
        iteration_found: int,
    ):
        """Register a visited point and its metadata.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.
        feasible : bool
            Whether the point is feasible.
        objective : float
            Objective value (or penalty value for infeasible points).
        source : str
            Provenance label (e.g., "Neighbor", "Anchor").
        iteration_found : int
            Iteration counter at which the point was first evaluated.
        """
        self.point_info[point] = {
            "feasible": feasible,
            "objective": objective,
            "source": source,
            "iteration_found": iteration_found,
        }

    def is_visited(self, point: tuple[int, ...]) -> bool:
        """Check whether a point has already been evaluated.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.

        Returns
        -------
        bool
            ``True`` if the point is present in the registry.
        """
        return point in self.point_info

    def get_info(self, point: tuple[int, ...]) -> dict[str, object] | None:
        """Get stored metadata for a point.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.

        Returns
        -------
        dict[str, object] or None
            Metadata dictionary if present; otherwise ``None``.
        """
        return self.point_info.get(point)

    def get_cached_value(self, point: tuple[int, ...]) -> float | None:
        """Get the cached objective value for a visited point.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.

        Returns
        -------
        float or None
            Cached objective value, or ``None`` if the point is unknown.
        """
        info = self.point_info.get(point)
        if info:
            return info["objective"]
        return None

    def is_valid_point(self, point: tuple[int, ...]) -> bool:
        """Check whether a point lies within configured bounds.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point.

        Returns
        -------
        bool
            ``True`` if the point is within all bounds, or if no bound
            information is available.
        """
        if not self.external_var_info_list:
            return True

        return all(
            info.LB <= val <= info.UB
            for val, info in zip(point, self.external_var_info_list)
        )

    def get_best_solution(
        self, sense=None
    ) -> tuple[tuple[int, ...] | None, float | None]:
        """Return the best feasible point found so far.

        Parameters
        ----------
        sense : {minimize, maximize}, optional
            Objective sense used to determine "best". Defaults to minimize.

        Returns
        -------
        (tuple[int, ...] or None, float or None)
            ``(best_point, best_objective)`` if any feasible point exists;
            otherwise ``(None, None)``.
        """
        from pyomo.core import minimize as _minimize

        if sense is None:
            sense = _minimize

        feasible_candidates = {
            pt: data["objective"]
            for pt, data in self.point_info.items()
            if data["feasible"]
        }

        if not feasible_candidates:
            return None, None

        if sense == _minimize:
            best_point = min(feasible_candidates, key=feasible_candidates.get)
        else:
            best_point = max(feasible_candidates, key=feasible_candidates.get)
        return best_point, feasible_candidates[best_point]


ExternalVarInfo = namedtuple(
    'ExternalVarInfo',
    [
        'exactly_number',  # number of external variables for this type
        'Boolean_vars',  # list with names of the ordered Boolean variables to be reformulated
        'UB',  # upper bound on external variable
        'LB',  # lower bound on external variable
    ],
)


class _GDPoptDiscreteAlgorithm(_GDPoptAlgorithm):
    """Base class for GDPopt discrete algorithms.

    Notes
    -----
    This base class centralizes the common discrete-search machinery and uses
    :class:`~pyomo.contrib.gdpopt.discrete_algorithm_base_class.DiscreteDataManager`
    to track evaluated points.

    Developer notes (relative to LDSDA)
            - Direction generation and subproblem-result handling are reused.
            - Neighbor validity checks and external-variable extraction were
                refactored to use the data manager.
            - Discrete-point evaluation and neighbor generation were factored into
                dedicated helper methods.
    """

    def __init__(self, **kwds):
        """Initialize the discrete algorithm base.

        Parameters
        ----------
        **kwds
            Forwarded to the GDPopt base algorithm constructor.
        """
        super().__init__(**kwds)
        self.data_manager = DiscreteDataManager()

    def _ensure_dae_compatibility(self, model, logger=None):
        """Apply any DAE-specific preprocessing needed by discrete algorithms.

        By default, this delegates to the shared GDPopt helper that
        reconstructs disjunct constraints after DAE discretization. Discrete
        algorithms may override this hook if they need additional
        compatibility handling.
        """
        return self._reconstruct_disjunct_constraints_if_dae(model, logger)

    def _cache_point_solution(self, point, solved_model):
        """Cache variable values for a point.

        Parameters
        ----------
        point : iterable[int]
            External-variable point.
        solved_model : Block
            A solved model instance (typically the cloned subproblem) that
            contains primal variable values.

        Notes
        -----
        Cache keys are based on *original-model* variable ComponentUID strings.
        Values are retrieved from the corresponding components on `solved_model`
        using `ComponentUID(orig_var).find_component_on(solved_model)`.

        This avoids mismatches between clone/transformation-specific UIDs and
        the original model's UIDs when replaying cached solutions.
        """
        point = tuple(point)

        algebraic = {}
        for ov in getattr(self.original_util_block, "algebraic_variable_list", []):
            uid = str(ComponentUID(ov))
            cuid = ComponentUID(ov)
            if hasattr(cuid, 'find_component_on'):
                sv = cuid.find_component_on(solved_model)
            else:
                sv = cuid.find_component(solved_model)
            algebraic[uid] = None if sv is None else sv.value

        boolean = {}
        for ob in getattr(self.original_util_block, "boolean_variable_list", []):
            uid = str(ComponentUID(ob))
            cuid = ComponentUID(ob)
            if hasattr(cuid, 'find_component_on'):
                sb = cuid.find_component_on(solved_model)
            else:
                sb = cuid.find_component(solved_model)
            val = None
            if sb is not None:
                # Prefer associated binary value when available because logical
                # transformations may not populate BooleanVar.value consistently.
                try:
                    abin = sb.get_associated_binary()
                except Exception:
                    abin = None
                if abin is not None and abin.value is not None:
                    val = abin.value
                else:
                    val = sb.value
            boolean[uid] = val

        self.data_manager.store_solution(
            point, {"algebraic": algebraic, "boolean": boolean}
        )

    def _load_incumbent_from_solution_cache(self, point, logger=None):
        """Load incumbent buffers from a cached solution payload.

        Parameters
        ----------
        point : iterable[int]
            External-variable point to load.
        logger : logging.Logger, optional
            Logger used for debug messages when no cached payload exists.

        Returns
        -------
        bool
            ``True`` if a cached payload was found and incumbent buffers
            (``incumbent_continuous_soln`` and ``incumbent_boolean_soln``)
            were updated; otherwise ``False``.

        Notes
        -----
        This method updates incumbent buffers *only*; it does not directly
        assign values onto the user's original model. The transfer to the
        original model occurs in the GDPopt base algorithm via
        ``_transfer_incumbent_to_original_model``.
        """

        point = tuple(point)
        payload = self.data_manager.get_solution(point)
        if payload is None:
            if logger is not None:
                logger.debug("No cached solution available for point %s", point)
            return False

        algebraic_map = payload.get("algebraic", {})
        boolean_map = payload.get("boolean", {})

        new_cont = [
            algebraic_map.get(str(ComponentUID(v)))
            for v in self.original_util_block.algebraic_variable_list
        ]
        new_bool = [
            boolean_map.get(str(ComponentUID(v)))
            for v in self.original_util_block.boolean_variable_list
        ]

        # Defensive: do not clobber a valid incumbent with an unmapped cache entry.
        # Only trigger this guard when there are algebraic variables and none of
        # them (nor any boolean variables, if present) are mapped in the payload.
        has_algebraic = bool(self.original_util_block.algebraic_variable_list)
        has_boolean = bool(self.original_util_block.boolean_variable_list)
        all_cont_none = has_algebraic and all(val is None for val in new_cont)
        all_bool_none = has_boolean and all(val is None for val in new_bool)
        if all_cont_none and (not has_boolean or all_bool_none):
            if logger is not None:
                logger.debug(
                    "Cached payload for point %s did not map to original algebraic/boolean vars; skipping incumbent overwrite.",
                    point,
                )
            return False

        self.incumbent_continuous_soln = new_cont
        self.incumbent_boolean_soln = new_bool
        return True

    def _get_external_information(self, util_block, config):
        """Extract external-variable metadata from the working model.

        This inspects the configured logical constraints and/or disjunctions
        and creates a list of external-variable descriptors used to map GDP
        structure into a discrete (integer) search space.

        Parameters
        ----------
        util_block : Block
            GDPopt utility block attached to the working model.
        config : ConfigBlock
            GDPopt configuration block. Uses ``logical_constraint_list``,
            ``disjunction_list``, and ``starting_point``.

        Raises
        ------
        ValueError
            If a configured logical constraint is not an ``ExactlyExpression``.
        ValueError
            If an ``Exactly(N)`` constraint has ``N > 1``.
        ValueError
            If the length of ``config.starting_point`` does not match the
            number of derived external variables.
        """
        util_block.external_var_info_list = []

        reformulation_summary = []
        # Identify the variables that can be reformulated by performing a loop over logical constraints

        if config.logical_constraint_list is not None:
            for c in util_block.config_logical_constraint_list:
                if not isinstance(c.body, ExactlyExpression):
                    raise ValueError(
                        "The logical_constraint_list config should be a list of ExactlyExpression logical constraints."
                    )
                # TODO: in the first version, we don't support more than one exactly constraint.
                exactly_number = c.body.args[0]
                if exactly_number > 1:
                    raise ValueError("The function only works for exactly_number = 1")
                sorted_boolean_var_list = c.body.args[1:]
                util_block.external_var_info_list.append(
                    ExternalVarInfo(
                        exactly_number=1,
                        Boolean_vars=sorted_boolean_var_list,
                        UB=len(sorted_boolean_var_list),
                        LB=1,
                    )
                )
                reformulation_summary.append(
                    [
                        1,
                        len(sorted_boolean_var_list),
                        [boolean_var.name for boolean_var in sorted_boolean_var_list],
                    ]
                )

        if config.disjunction_list is not None:
            for disjunction in util_block.config_disjunction_list:
                sorted_boolean_var_list = [
                    disjunct.indicator_var for disjunct in disjunction.disjuncts
                ]
                util_block.external_var_info_list.append(
                    ExternalVarInfo(
                        exactly_number=1,
                        Boolean_vars=sorted_boolean_var_list,
                        UB=len(sorted_boolean_var_list),
                        LB=1,
                    )
                )
                reformulation_summary.append(
                    [
                        1,
                        len(sorted_boolean_var_list),
                        [boolean_var.name for boolean_var in sorted_boolean_var_list],
                    ]
                )

        # Set the external variable information in the data manager (after we
        # have collected all sources of external variables).
        self.data_manager.set_external_info(util_block.external_var_info_list)
        config.logger.info("Reformulation Summary:")
        config.logger.info("  Index | Ext Var | LB | UB | Associated Boolean Vars")
        for idx, (ext_var, ub, boolean_var_names) in enumerate(
            reformulation_summary, start=1
        ):
            config.logger.info(
                "  %5d | %7d | %2d | %2d | %s",
                idx,
                ext_var,
                1,
                ub,
                ", ".join(boolean_var_names),
            )
        self.number_of_external_variables = sum(
            external_var_info.exactly_number
            for external_var_info in util_block.external_var_info_list
        )
        if self.number_of_external_variables != len(config.starting_point):
            raise ValueError(
                "The length of the provided starting point doesn't equal the number of disjunctions."
            )

    def _fix_disjunctions_with_external_var(self, external_var_values_list):
        """Fix Boolean variables to match an external-variable point.

        Parameters
        ----------
        external_var_values_list : tuple[int, ...] or list[int]
            External-variable values. Each value is interpreted as 1-based
            index selecting the active Boolean among the associated list.

        Returns
        -------
        None
        """
        for external_variable_value, external_var_info in zip(
            external_var_values_list,
            self.working_model_util_block.external_var_info_list,
        ):
            for idx, boolean_var in enumerate(external_var_info.Boolean_vars):
                # external_variable_value is 1-based (usually)
                is_active = idx == external_variable_value - 1

                boolean_var.fix(is_active)
                if boolean_var.get_associated_binary() is not None:
                    boolean_var.get_associated_binary().fix(1 if is_active else 0)

    def _solve_discrete_point(self, point, search_type: SearchPhase | str, config):
        """Evaluate a single discrete point and register the result.

        This wrapper handles caching (skip if already visited), fixing the
        working model to the requested point, and registering feasibility and
        objective information in the data manager.

        Parameters
        ----------
        point : tuple[int, ...]
            External-variable point to evaluate.
        search_type : SearchPhase | str
            Label describing why the point is being evaluated (e.g.,
            ``SearchPhase.ANCHOR`` or ``"Anchor"``).
        config : ConfigBlock
            GDPopt configuration block.
            Contains ``infinity_output`` used as a penalty for infeasible points.

        Returns
        -------
        (bool, float)
            ``(primal_improved, objective)``.

            - ``primal_improved`` indicates whether the solve improved the
              solver's incumbent bound.
            - ``objective`` is the objective value.
            - For infeasible points, ``objective`` returns a penalty value.
            - This penalty is defined by ``config.infinity_output`` (with sign
              chosen according to the optimization sense).

        Notes
        -----
        In this method, feasibility is determined solely by the result of
        ``_solve_GDP_subproblem``:

        - If ``primal_bound`` is ``None``, the discrete point is treated as
          infeasible and ``config.infinity_output`` (with an appropriate sign)
          is used as a finite numerical penalty for the objective.
        - If ``primal_bound`` is a numeric value, the point is treated as
          feasible and that value is used directly as the objective.

        Using a large finite penalty instead of ``inf`` helps to prevent
        numerical issues in the master problem while still clearly
        distinguishing infeasible points from feasible ones.
        """
        # 1. Check if already visited (optional, depending on algorithm logic)
        # Some algos might re-evaluate, but usually we skip.
        if self.data_manager.is_visited(point):
            cached_obj = self.data_manager.get_cached_value(point)
            if config.logger is not None and hasattr(self, 'log_formatter'):
                try:
                    self._log_current_state(
                        config.logger,
                        f"Skipped {search_type}",
                        point,
                        primal_improved=False,
                    )
                except Exception:
                    # Logging is best-effort only; failures here must not
                    # interrupt the optimization algorithm.
                    pass
            return False, cached_obj

        # 3. Solve the subproblem (Relies on implementation in child class)
        primal_improved, primal_bound = self._solve_GDP_subproblem(
            point, search_type, config
        )

        # 4. Normalize result and register the visit
        # NOTE: Not all discrete algorithms define an explicit infeasibility
        # penalty. When available, infinity_output is used as a finite penalty.
        if primal_bound is None:
            feasible = False
            if hasattr(config, 'infinity_output'):
                # Use sign-aware penalty: positive for minimization, negative for maximization.
                # This ensures infeasible points always look bad regardless of optimization sense.
                penalty_sign = 1 if self.objective_sense == minimize else -1
                objective = penalty_sign * config.infinity_output
            else:
                objective = float('inf')
        else:
            # Point is feasible if the solver returned a bound
            feasible = True
            objective = primal_bound

        self.data_manager.add(
            point,
            feasible=feasible,
            objective=objective,
            source=str(search_type),
            iteration_found=int(getattr(self, 'iteration', 0)),
        )

        return primal_improved, objective

    def _ensure_single_clone_subproblem(self, config):
        """Build the pre-transformed subproblem once (single-clone strategy).

        Instead of cloning + transforming the working model for every
        subproblem evaluation, this creates a single transformed copy at
        the first call and reuses it for all subsequent evaluations.  The
        external variables are controlled by fixing / unfixing their
        associated binary variables between solves.

        Trade-offs vs per-call clone:
          + Drastically reduces peak memory (one transformed copy, not two)
          + Eliminates per-subproblem build / transform overhead
          - Solver state (basis, cuts) may leak between evaluations
          - BigM constraints for inactive disjuncts remain (solver presolve
            handles trivial constraints from fixed variables efficiently)
          - Only valid when subproblems use BigM reformulation (not Hull),
            which is the default for LDBD/LDSDA
        """
        if hasattr(self, '_single_clone_sub'):
            return  # already built

        # Clone once from the working model (which already has fast_linearize
        # + logical_to_linear applied from the _solve_gdp init in ldbd/ldsda).
        # Only BigM remains to be applied.
        sub = self.working_model.clone()

        sub_util = sub.component(self.original_util_block.name)
        for attr in (
            "disjunct_list", "algebraic_variable_list",
            "boolean_variable_list", "binary_variable_list",
            "transformed_boolean_variable_list",
        ):
            if hasattr(sub_util, attr):
                delattr(sub_util, attr)
        add_disjunct_list(sub_util)
        add_algebraic_variable_list(sub_util)
        add_boolean_variable_lists(sub_util)
        add_transformed_boolean_variable_list(sub_util)

        with SuppressInfeasibleWarning():
            TransformationFactory('gdp.bigm').apply_to(sub)

        self._single_clone_sub = sub
        self._single_clone_util = sub_util

        # Create a persistent solver if requested, to avoid memory leaks
        # from repeated SolverFactory calls in configure_and_call_solver.
        if 'persistent' in str(config.subproblem_solver):
            from pyomo.opt import SolverFactory
            self._persistent_opt = SolverFactory(config.subproblem_solver)
            self._persistent_opt.set_instance(sub)
        else:
            self._persistent_opt = None

        # Cache references to external-variable binaries for fast fix/unfix
        self._ext_var_binaries = []
        for ev_info in self.working_model_util_block.external_var_info_list:
            bin_list = []
            for bv in ev_info.Boolean_vars:
                wm_bv = sub.find_component(bv)
                if wm_bv is not None:
                    ab = wm_bv.get_associated_binary()
                    bin_list.append(ab if ab is not None else wm_bv)
                else:
                    bin_list.append(None)
            self._ext_var_binaries.append(bin_list)

    def _solve_GDP_subproblem(
        self, external_var_value, search_type: SearchPhase | str, config
    ):
        """Solve the GDP subproblem with disjunctions fixed by external variables.

        Uses single-clone strategy: one pre-transformed subproblem is reused
        across all evaluations with fix/unfix of external variable binaries.

        Returns
        -------
        (primal_improved, primal_bound)
            primal_bound is a float objective value when solvable, or None when
            the subproblem is infeasible or fails.
        """
        # Ensure the single-clone subproblem exists
        self._ensure_single_clone_subproblem(config)
        subproblem = self._single_clone_sub
        sub_util = self._single_clone_util

        # Fix external variable binaries according to the proposed point
        _popt = self._persistent_opt
        for ev_idx, ev_info in enumerate(
            self.working_model_util_block.external_var_info_list
        ):
            ext_val = external_var_value[ev_idx]  # 1-based index
            bin_list = self._ext_var_binaries[ev_idx]
            for j, bvar in enumerate(bin_list):
                if bvar is not None:
                    bvar.fix(1 if (j + 1) == ext_val else 0)
                    if _popt is not None:
                        _popt.update_var(bvar)

        with SuppressInfeasibleWarning():
            try:
                # Single-clone: skip destructive presolve (fbbt, propagate_fixed_vars)
                # because they modify the model in place and would corrupt reuse.
                # Gurobi's internal presolve handles fixed-variable propagation.
                pass
            except InfeasibleConstraintException:
                return False, None

            # TODO： After Mindtpy supports solving MIPs and NLPs, we can route to the appropriate solver instead of always calling Mindtpy for the MINLP subproblems. This will likely require some refactoring of the current solve_GDP_subproblem method. Issue https://github.com/Pyomo/pyomo/issues/3855 tracks this future enhancement.
            def _classify_algebraic_model(model):
                """Classify an algebraic model as LP/MIP/NLP/MINLP.

                Classification is based on whether any unfixed discrete
                variables remain and whether any active objective/constraint
                expressions are nonlinear.
                """
                has_discrete = False
                for v in model.component_data_objects(Var, active=True):
                    if v.fixed:
                        continue
                    if v.is_binary() or v.is_integer():
                        has_discrete = True
                        break

                is_nonlinear = False
                # Check objective(s)
                for obj in model.component_data_objects(Objective, active=True):
                    deg = polynomial_degree(obj.expr)
                    if deg not in (0, 1):
                        is_nonlinear = True
                        break
                # Check constraints only if objective looks linear
                if not is_nonlinear:
                    for con in model.component_data_objects(Constraint, active=True):
                        deg = polynomial_degree(con.body)
                        if deg not in (0, 1):
                            is_nonlinear = True
                            break

                if has_discrete and is_nonlinear:
                    return "minlp"
                if has_discrete:
                    return "mip"
                if is_nonlinear:
                    return "nlp"
                return "lp"

            subproblem_args = dict(config.subproblem_solver_args)

            config.call_before_subproblem_solve(self, subproblem, sub_util)

            # Solver routing:
            # - If the user selected MindtPy as the subproblem meta-solver, only
            #   use it for true MINLPs (discrete + nonlinear). For NLP / LP / MIP
            #   subproblems, solve directly with the configured subsolver.
            # - For direct solvers, call the configured solver and ensure primal
            #   values are loaded onto the model.
            if config.subproblem_solver == "mindtpy":
                problem_class = _classify_algebraic_model(subproblem)

                if problem_class in {"lp", "mip"}:
                    mip_solver = subproblem_args.get("mip_solver", None)
                    if mip_solver is None:
                        raise ValueError(
                            "subproblem_solver='mindtpy' requires "
                            "subproblem_solver_args['mip_solver'] to solve LP/MIP subproblems."
                        )
                    mip_args = dict(subproblem_args.get("mip_solver_args", {}))
                    mip_args.setdefault("load_solutions", True)
                    sub_results = configure_and_call_solver(
                        subproblem,
                        mip_solver,
                        mip_args,
                        'MIP',
                        self.timing,
                        config.time_limit,
                    )

                elif problem_class == "nlp":
                    nlp_solver = subproblem_args.get("nlp_solver", None)
                    if nlp_solver is None:
                        raise ValueError(
                            "subproblem_solver='mindtpy' requires "
                            "subproblem_solver_args['nlp_solver'] to solve NLP subproblems."
                        )
                    nlp_args = dict(subproblem_args.get("nlp_solver_args", {}))
                    nlp_args.setdefault("load_solutions", True)
                    sub_results = configure_and_call_solver(
                        subproblem,
                        nlp_solver,
                        nlp_args,
                        'NLP',
                        self.timing,
                        config.time_limit,
                    )

                else:
                    # MINLP: use MindtPy as requested
                    subproblem_args.pop("load_solutions", None)
                    sub_results = configure_and_call_solver(
                        subproblem,
                        "mindtpy",
                        subproblem_args,
                        'MINLP',
                        self.timing,
                        config.time_limit,
                    )
                    try:
                        subproblem.solutions.load_from(sub_results)
                    except Exception:
                        pass

            else:
                subproblem_args.setdefault("load_solutions", True)
                if self._persistent_opt is not None:
                    opt = self._persistent_opt
                    solver_args = {k: v for k, v in subproblem_args.items()
                                   if k != 'load_solutions'}
                    with SuppressInfeasibleWarning():
                        try:
                            sub_results = opt.solve(load_solutions=True, **solver_args)
                        except ValueError as err:
                            if 'bad status' in str(err):
                                from pyomo.opt import SolverResults as _SR
                                sub_results = _SR()
                                sub_results.solver.termination_condition = tc.error
                            else:
                                raise
                else:
                    sub_results = configure_and_call_solver(
                        subproblem,
                        config.subproblem_solver,
                        subproblem_args,
                        'Subproblem',
                        self.timing,
                        config.time_limit,
                    )

            config.call_after_subproblem_solve(self, subproblem, sub_util)
            # Use the results from the solver we actually ran
            result = sub_results

            primal_improved = self._handle_subproblem_result(
                result, subproblem, external_var_value, config, search_type
            )

            # Only report an objective value when we have a usable primal
            # solution loaded onto the model.
            primal_bound = self._primal_bound_from_results(result, subproblem)

        # Unfix external variable binaries for next evaluation
        for bin_list in self._ext_var_binaries:
            for bvar in bin_list:
                if bvar is not None:
                    bvar.unfix()
                    if _popt is not None:
                        _popt.update_var(bvar)

        return primal_improved, primal_bound

    def _primal_bound_from_results(self, results, model):
        """Return a numeric primal bound when a usable solution is present.

        Parameters
        ----------
        results : SolverResults or None
            Solver results object.
        model : ConcreteModel
            Model instance that should contain loaded primal values.

        Returns
        -------
        float or None
            Objective value / bound when available, else ``None``.

        Notes
        -----
        Some solver interfaces can return a termination condition suggesting a
        feasible solve while not actually loading primal values onto the model.
        In those cases, evaluating the objective can raise; we treat that as
        unavailable and return ``None``.
        """
        if results is None:
            return None

        term_cond = getattr(
            getattr(results, 'solver', None), 'termination_condition', None
        )
        if term_cond not in {
            tc.optimal,
            tc.feasible,
            tc.globallyOptimal,
            tc.locallyOptimal,
            tc.maxTimeLimit,
            tc.maxIterations,
            tc.maxEvaluations,
        }:
            return None

        # NOTE:
        # What we do is just grab the first active objective and evaluate it,
        # not the actual primal bound
        try:
            obj = next(model.component_data_objects(Objective, active=True))
        except StopIteration:
            return None

        primal_bound = value(obj, exception=False)
        return primal_bound

    def _get_directions(self, dimension, config):
        """Generate neighborhood search directions.

        Parameters
        ----------
        dimension : int
            Dimensionality of the external-variable space.
        config : ConfigBlock
            Configuration block specifying the direction norm.

        Returns
        -------
        list[tuple[int, ...]]
            Direction vectors.

            - If ``config.direction_norm == DirectionNorm.L2``: standard basis
              vectors and their negatives.
            - If ``config.direction_norm == DirectionNorm.Linf``: all
              combinations from ``{-1, 0, 1}^dimension`` excluding the zero
              vector.
        """
        if config.direction_norm == DirectionNorm.L2:
            directions = []
            for i in range(dimension):
                directions.append(tuple([0] * i + [1] + [0] * (dimension - i - 1)))
                directions.append(tuple([0] * i + [-1] + [0] * (dimension - i - 1)))
            return directions
        elif config.direction_norm == DirectionNorm.Linf:
            directions = list(it.product([-1, 0, 1], repeat=dimension))
            directions.remove((0,) * dimension)  # Remove the zero direction
            return directions

        raise ValueError(
            "Unrecognized direction_norm=%r (expected %s or %s)"
            % (config.direction_norm, DirectionNorm.L2, DirectionNorm.Linf)
        )

    def _check_valid_neighbor(self, neighbor):
        """Check whether a neighbor point is valid.

        A neighbor is valid if it has not been evaluated and lies within the
        configured bounds.

        Parameters
        ----------
        neighbor : tuple[int, ...]
            Candidate neighbor point.

        Returns
        -------
        bool
            ``True`` if the neighbor is valid.
        """
        if self.data_manager.is_visited(neighbor):
            return False
        if not self.data_manager.is_valid_point(neighbor):
            return False
        return True

    def _generate_neighbors(self, current_point, config):
        """Generate valid, unvisited neighbors from a current point.

        Parameters
        ----------
        current_point : tuple[int, ...]
            Current external-variable point.
        config : ConfigBlock
            GDPopt configuration block.

        Returns
        -------
        list[tuple[tuple[int, ...], tuple[int, ...]]]
            List of ``(neighbor_point, direction)`` pairs.
        """
        directions = self._get_directions(self.number_of_external_variables, config)
        valid_neighbors = []

        for direction in directions:
            neighbor = tuple(map(sum, zip(current_point, direction)))

            # Use DataManager to check bounds and visited status
            if self.data_manager.is_valid_point(
                neighbor
            ) and not self.data_manager.is_visited(neighbor):
                valid_neighbors.append((neighbor, direction))

        return valid_neighbors

    def _handle_subproblem_result(
        self, subproblem_result, subproblem, external_var_value, config, search_type
    ):
        """Process the result of a discrete subproblem solve.

        This inspects the solver termination condition, updates bounds when
        appropriate, and logs status.

        Parameters
        ----------
        subproblem_result : SolverResults
            Solver results object.
        subproblem : ConcreteModel
            Subproblem model instance.
        external_var_value : tuple[int, ...]
            External-variable point used to create the subproblem.
        config : ConfigBlock
            GDPopt configuration block.
        search_type : str
            Label for logging (e.g., "Neighbor").

        Returns
        -------
        bool
            ``True`` if the primal bound improved; ``False`` otherwise.
        """
        if subproblem_result is None:
            return False
        if subproblem_result.solver.termination_condition in {
            tc.optimal,
            tc.feasible,
            tc.globallyOptimal,
            tc.locallyOptimal,
            tc.maxTimeLimit,
            tc.maxIterations,
            tc.maxEvaluations,
        }:

            # Skip _cache_point_solution — ComponentUID.find_component_on()
            # is O(n_vars * model_size) per call, causing ~11s overhead per
            # subproblem on large models (270K vars × 1.4M constraints).

            primal_bound = self._primal_bound_from_results(
                subproblem_result, subproblem
            )
            if primal_bound is None:
                # Termination condition suggested feasibility, but we do not
                # have a reliable primal objective value.
                return False
            primal_improved = self._update_bounds_after_solve(
                search_type,
                primal=primal_bound,
                logger=config.logger,
                current_point=external_var_value,
            )
            if primal_improved:
                self.update_incumbent(
                    subproblem.component(self.original_util_block.name)
                )
            return primal_improved
        return False

    def _log_header(self, logger):
        """Log the tabular header for discrete-search progress.

        Parameters
        ----------
        logger : logging.Logger
            Logger to write to.
        """
        logger.info(
            '================================================================='
            '===================================='
        )
        logger.info(
            '{:^9} | {:^15} | {:^20} | {:^11} | {:^11} | {:^8} | {:^7}\n'.format(
                'Iteration',
                'Search Type',
                'External Variables',
                'Lower Bound',
                'Upper Bound',
                'Gap',
                'Time(s)',
            )
        )

    def _log_current_state(
        self, logger, search_type, current_point, primal_improved=False
    ):
        """Log a single iteration state line.

        Parameters
        ----------
        logger : logging.Logger
            Logger to write to.
        search_type : str
            Label for the current action (e.g., "Anchor", "Neighbor").
        current_point : tuple[int, ...]
            External-variable point.
        primal_improved : bool, optional
            Whether the primal bound improved.
        """
        star = "*" if primal_improved else ""
        logger.info(
            self.log_formatter.format(
                self.iteration,
                search_type,
                str(current_point),
                self.LB,
                self.UB,
                self.relative_gap(),
                get_main_elapsed_time(self.timing),
                star,
            )
        )

    def _update_bounds_after_solve(
        self, search_type, primal=None, dual=None, logger=None, current_point=None
    ):
        """Update bounds after a subproblem solve and optionally log state.

        Parameters
        ----------
        search_type : str
            Label for logging.
        primal : float, optional
            New primal bound candidate.
        dual : float, optional
            New dual bound candidate.
        logger : logging.Logger, optional
            Logger used to log state.
        current_point : tuple[int, ...], optional
            Point associated with the update.

        Returns
        -------
        bool
            ``True`` if the primal bound improved.
        """
        primal_improved = self._update_bounds(primal, dual)
        if logger is not None:
            self._log_current_state(logger, search_type, current_point, primal_improved)

        return primal_improved
