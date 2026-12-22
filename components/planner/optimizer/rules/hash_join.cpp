#include "hash_join.hpp"

#include "join_utils.hpp"

#include <components/expressions/compare_expression.hpp>
#include <components/logical_plan/node_join.hpp>
#include <core/tracy/tracy.hpp>

namespace components::planner::optimizer {

    namespace {
        namespace ce = components::expressions;
        namespace lp = components::logical_plan;

        // A single eq whose operands each read one side, one per side; the left side's operand is moved first.
        bool is_hash_condition(const ce::expression_ptr& expr, size_t left_width) {
            if (!expr || expr->group() != ce::expression_group::compare) {
                return false;
            }
            auto* cmp = static_cast<ce::compare_expression_t*>(expr.get());
            if (cmp->type() != ce::compare_type::eq) {
                return false;
            }
            const size_t l = operand_side(cmp->left(), left_width);
            const size_t r = operand_side(cmp->right(), left_width);
            if (l == no_input || r == no_input || l == r) {
                return false;
            }
            if (l == right_input) {
                ce::param_storage left = std::move(cmp->left());
                cmp->left() = std::move(cmp->right());
                cmp->right() = std::move(left);
            }
            return true;
        }

        // CROSS has no equi-condition; INVALID is rejected during planning. A LATERAL join reads its inner per outer
        // row, so it is never hashed.
        bool is_equi_joinable(const lp::node_join_t& join) {
            using jt = lp::join_type;
            const auto t = join.type();
            return !join.is_lateral() && (t == jt::inner || t == jt::left || t == jt::right || t == jt::full ||
                                          t == jt::semi || t == jt::anti);
        }

        lp::node_ptr try_rewrite_join(const lp::node_ptr& node) {
            auto* join = static_cast<lp::node_join_t*>(node.get());
            if (!is_equi_joinable(*join) || node->expressions().empty() ||
                !node->children().front()->has_output_types()) {
                return node;
            }
            if (is_hash_condition(node->expressions().front(), node->children().front()->output_types().size())) {
                join->set_algo(lp::node_join_t::join_algo::hash);
            }
            return node;
        }
    } // namespace

    logical_plan::node_ptr rewrite_hash_joins(std::pmr::memory_resource* /*resource*/, logical_plan::node_ptr root) {
        OTB_ZONE_N("optimizer::rewrite_hash_joins");
        return walk_join(root, try_rewrite_join);
    }

} // namespace components::planner::optimizer
