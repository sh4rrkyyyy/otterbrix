#pragma once

#include <components/logical_plan/index_facts.hpp>
#include <components/logical_plan/node.hpp>
#include <components/logical_plan/param_storage.hpp>
#include <unordered_map>

namespace components::planner::optimizer {

    logical_plan::node_ptr rewrite_range_joins(std::pmr::memory_resource* resource,
                                               logical_plan::node_ptr root,
                                               const logical_plan::index_facts_t& indexes);

    void choose_index_join_sides(
        const logical_plan::node_ptr& root,
        const logical_plan::index_facts_t& indexes,
        const std::pmr::unordered_map<catalog::oid_t, uint64_t>& row_counts,
        const logical_plan::storage_parameters& parameters);

} // namespace components::planner::optimizer
