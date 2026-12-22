#pragma once

#include <components/logical_plan/index_facts.hpp>
#include <components/logical_plan/node.hpp>

namespace components::planner::optimizer {

    logical_plan::node_ptr rewrite_range_joins(std::pmr::memory_resource* resource,
                                               logical_plan::node_ptr root,
                                               const logical_plan::index_facts_t& indexes);

} // namespace components::planner::optimizer
