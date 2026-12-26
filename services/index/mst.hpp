#pragma once

#include "nsg_index.hpp"

#include <cstddef>
#include <memory_resource>
#include <span>
#include <vector>

namespace services::index {

    class mst_t final {
    public:
        using node_id_t = nsg_index_t::node_id_t;
        static constexpr node_id_t entrypoint_parent = -1;

        struct edge_t {
            node_id_t u;
            node_id_t v;
            float weight;
        };

        struct window_order_entry_t {
            node_id_t node;
            node_id_t parent;
            size_t children_count;
        };

        explicit mst_t(std::pmr::memory_resource* resource);

        [[nodiscard]] core::error_t build(const nsg_index_t& index);
        [[nodiscard]] std::span<const edge_t> edges() const noexcept;
        [[nodiscard]] core::result_wrapper_t<std::pmr::vector<window_order_entry_t>>
        build_window_order(const nsg_index_t& index, std::span<const float> entrypoint) const;

    private:
        std::pmr::vector<edge_t> edges_;
    };

} // namespace services::index
