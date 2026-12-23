#include "range_join.hpp"

#include "join_utils.hpp"

#include <components/expressions/compare_expression.hpp>
#include <components/expressions/function_expression.hpp>
#include <components/logical_plan/effective_table_oid.hpp>
#include <components/logical_plan/node_aggregate.hpp>
#include <components/logical_plan/node_join.hpp>
#include <core/tracy/tracy.hpp>

namespace components::planner::optimizer {

    namespace {
        namespace ce = components::expressions;
        namespace lp = components::logical_plan;

        const lp::node_aggregate_t* indexed_input(const lp::index_facts_t& indexes,
                                                 const lp::node_ptr& input,
                                                 const ce::key_t& key) {
            if (input->type() != lp::node_type::aggregate_t ||
                !indexes.has_index_on(input->table_oid(), key, lp::index_type::nsg)) {
                return nullptr;
            }
            const auto& scan = static_cast<const lp::node_aggregate_t&>(*input);
            for (const auto& child : scan.children()) {
                if (child->type() != lp::node_type::match_t) {
                    return nullptr;
                }
            }
            return &scan;
        }

        ce::function_expression_t* get_l2_distance(ce::param_storage& op) {
            if (!ce::is_expr(op)) {
                return nullptr;
            }
            const auto& expr = ce::as_expr(op);
            if (!expr || expr->group() != ce::expression_group::function) {
                return nullptr;
            }
            auto* func = static_cast<ce::function_expression_t*>(expr.get());
            return func->function_uid() == compute::l2_distance_uid && func->args().size() == 2 ? func : nullptr;
        }

        bool are_compatible_embeddings(
            const types::complex_logical_type& left,
            const types::complex_logical_type& right) {

            using types::logical_type;
            using types::array_logical_type_extension;

            if (left.type() != logical_type::ARRAY ||
                right.type() != logical_type::ARRAY) {
                return false;
            }

            if (left.child_type().type() != logical_type::FLOAT ||
                right.child_type().type() != logical_type::FLOAT) {
                return false;
            }

            const auto left_size =
                left.extension_as<array_logical_type_extension>()->size();

            const auto right_size =
                right.extension_as<array_logical_type_extension>()->size();

            return left_size > 0 && left_size == right_size;
        }

        bool is_range_condition(const lp::node_join_t& join, const lp::index_facts_t& indexes) {
            const auto& expr = join.expressions().front();
            if (!expr || expr->group() != ce::expression_group::compare) {
                return false;
            }
            auto* cmp = static_cast<ce::compare_expression_t*>(expr.get());
            // TODO: support <
            // TODO: think about supporting not only parameter for radius (e.g. some table column)
            if (cmp->type() != ce::compare_type::lte || !ce::is_parameter(cmp->right())) {
                return false;
            }

            auto* func = get_l2_distance(cmp->left());
            if (!func) {
                return false;
            }
            auto& args = func->args();
            if (!ce::is_key(args[0]) || !ce::is_key(args[1])) {
                return false;
            }
            const auto& left = join.children().front();
            const auto& right = join.children().back();
            const auto& left_types = left->output_types();
            const auto& right_types = right->output_types();
            const size_t left_width = left_types.size();
            const size_t l = operand_side(args[0], left_width);
            const size_t r = operand_side(args[1], left_width);
            if (l == no_input || r == no_input || l == r) {
                return false;
            }
            const auto& left_key = ce::as_key(args[l == left_input ? 0 : 1]);
            const auto& right_key = ce::as_key(args[l == left_input ? 1 : 0]);
            const size_t left_column = left_key.path().front();
            const size_t right_column = right_key.path().front() - left_width;
            if (!are_compatible_embeddings(left_types[left_column], right_types[right_column])) {
                return false;
            }

            if (!indexes.has_index_on(lp::effective_table_oid(left), left_key, lp::index_type::nsg) &&
                !indexes.has_index_on(lp::effective_table_oid(right), right_key, lp::index_type::nsg)) {
                return false;
            }
            if (l == right_input) {
                std::swap(args[0], args[1]);
            }
            return true;
        }

        bool is_range_joinable(const lp::node_join_t& join) {
            return !join.is_lateral() && join.type() == lp::join_type::inner;
        }

        lp::node_ptr try_rewrite_join(const lp::node_ptr& node, const lp::index_facts_t& indexes) {
            auto* join = static_cast<lp::node_join_t*>(node.get());
            if (!is_range_joinable(*join) || node->expressions().empty() ||
                !node->children().front()->has_output_types() || !node->children().back()->has_output_types()) {
                return node;
            }
            if (is_range_condition(*join, indexes)) {
                join->set_algo(lp::node_join_t::join_algo::index);
            }
            return node;
        }
    } // namespace

    logical_plan::node_ptr rewrite_range_joins(std::pmr::memory_resource* /*resource*/,
                                               logical_plan::node_ptr root,
                                               const logical_plan::index_facts_t& indexes) {
        OTB_ZONE_N("optimizer::rewrite_range_joins");
        return walk_join(root, [&](const lp::node_ptr& node) { return try_rewrite_join(node, indexes); });
    }

    void choose_index_join_sides(
        const logical_plan::node_ptr& root,
        const logical_plan::index_facts_t& indexes,
        const std::pmr::unordered_map<catalog::oid_t, uint64_t>& row_counts,
        const logical_plan::storage_parameters& parameters) {
        walk_join(root, [&](const lp::node_ptr& node) {
            auto& join = static_cast<lp::node_join_t&>(*node);
            if (join.algo() != lp::node_join_t::join_algo::index) {
                return node;
            }
            const auto& on = static_cast<const ce::compare_expression_t&>(*join.expressions().front());
            const auto& distance = static_cast<const ce::function_expression_t&>(*ce::as_expr(on.left()));
            const auto* left = indexed_input(indexes, join.children().front(), ce::as_key(distance.args()[0]));
            const auto* right = indexed_input(indexes, join.children().back(), ce::as_key(distance.args()[1]));
            if ((!left && !right) ||
                parameters.type(ce::as_parameter(on.right())).type() != types::logical_type::DOUBLE) {
                join.set_algo(lp::node_join_t::join_algo::nested);
                return node;
            }

            bool swapped = !right;
            if (left && right) {
                const auto l = row_counts.find(left->table_oid());
                const auto r = row_counts.find(right->table_oid());
                swapped = l != row_counts.end() && r != row_counts.end() && l->second > r->second;
            }
            join.set_index({lp::index_type::nsg, swapped});
            return node;
        });
    }

} // namespace components::planner::optimizer
