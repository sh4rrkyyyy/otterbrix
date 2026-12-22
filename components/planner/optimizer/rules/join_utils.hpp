#pragma once

#include "conjunct_utils.hpp"

#include <components/logical_plan/node_join.hpp>

namespace components::planner::optimizer {

    inline constexpr size_t left_input = 0;
    inline constexpr size_t right_input = 1;
    inline constexpr size_t no_input = SIZE_MAX;

    // A multi-element path is a nested-struct field access; those keys stay on the nested-loop join.
    inline size_t operand_side(expressions::param_storage& operand, size_t left_width) {
        return operand_input(
            operand,
            [left_width](const expressions::key_t& key) {
                if (key.path().size() != 1) {
                    return no_input;
                }
                return key.path().front() < left_width ? left_input : right_input;
            },
            no_input);
    }

    template<typename Rewrite>
    logical_plan::node_ptr walk_join(const logical_plan::node_ptr& node, const Rewrite& rewrite) {
        if (!node) {
            return node;
        }
        for (auto& child : node->children()) {
            child = walk_join(child, rewrite);
        }
        if (node->type() != logical_plan::node_type::join_t) {
            return node;
        }
        return rewrite(node);
    }

} // namespace components::planner::optimizer
