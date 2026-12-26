#include "mst.hpp"

#include <algorithm>
#include <boost/pending/disjoint_sets.hpp>
#include <cmath>
#include <faiss/utils/distances.h>
#include <utility>

namespace services::index {

    mst_t::mst_t(std::pmr::memory_resource* resource)
        : edges_(resource) {}

    core::error_t mst_t::build(const nsg_index_t& index) {
        auto* resource = edges_.get_allocator().resource();
        const auto count = index.size();
        if (count == 0) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is not built", resource}};
        }

        std::pmr::vector<edge_t> edges(resource);
        for (size_t i = 0; i < count; ++i) {
            const auto node = static_cast<node_id_t>(i);
            const auto neighbors = index.get_neighbors(node);
            if (neighbors.has_error()) {
                return neighbors.error();
            }
            const auto source = index.get_vector(node);
            if (source.has_error()) {
                return source.error();
            }
            for (auto neighbor : neighbors.value()) {
                if (node == neighbor) {
                    continue;
                }
                if (node > neighbor) {
                    const auto neighbor_neighbors = index.get_neighbors(neighbor);
                    if (neighbor_neighbors.has_error()) {
                        return neighbor_neighbors.error();
                    }
                    const auto outgoing = neighbor_neighbors.value();
                    if (std::ranges::find(outgoing, node) != outgoing.end()) {
                        continue;
                    }
                }
                const auto target = index.get_vector(neighbor);
                if (target.has_error()) {
                    return target.error();
                }
                const float weight = faiss::fvec_L2sqr(source.value().data(), target.value().data(), index.dimension());
                if (!std::isfinite(weight)) {
                    return core::error_t{core::error_code_t::invalid_parameter,
                                         std::pmr::string{"MST edge weight must be finite", resource}};
                }
                edges.push_back({node, neighbor, weight});
            }
        }

        std::ranges::sort(edges, {}, &edge_t::weight);
        boost::disjoint_sets_with_storage<> components(count);
        size_t selected = 0;
        for (const auto& edge : edges) {
            const auto first = components.find_set(static_cast<size_t>(edge.u));
            const auto second = components.find_set(static_cast<size_t>(edge.v));
            if (first == second) {
                continue;
            }
            components.link(first, second);
            edges[selected++] = edge;
            if (selected == count - 1) {
                break;
            }
        }
        if (selected != count - 1) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG graph is disconnected", resource}};
        }
        edges.resize(selected);
        edges.shrink_to_fit();
        edges_.swap(edges);
        return core::error_t::no_error();
    }

    std::span<const mst_t::edge_t> mst_t::edges() const noexcept { return edges_; }

    core::result_wrapper_t<std::pmr::vector<mst_t::window_order_entry_t>>
    mst_t::build_window_order(const nsg_index_t& index, std::span<const float> entrypoint) const {
        auto* resource = edges_.get_allocator().resource();
        const auto count = index.size();
        if (count == 0 || edges_.size() != count - 1) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"Offline MST is not ready for NSG index", resource}};
        }
        if (entrypoint.size() != index.dimension()) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"Entry point dimension does not match the NSG index", resource}};
        }

        const auto root = static_cast<node_id_t>(count);
        std::pmr::vector<std::pmr::vector<node_id_t>> tree(count + 1, resource);
        {
            const float max_weight = edges_.empty() ? 0. : edges_.back().weight;
            std::pmr::vector<edge_t> root_edges(resource);
            edge_t nearest{};
            for (size_t i = 0; i < count; ++i) {
                const auto node = static_cast<node_id_t>(i);
                const auto target = index.get_vector(node);
                if (target.has_error()) {
                    return target.error();
                }
                const float weight = faiss::fvec_L2sqr(entrypoint.data(), target.value().data(), entrypoint.size());
                if (!std::isfinite(weight)) {
                    return core::error_t{core::error_code_t::invalid_parameter,
                                         std::pmr::string{"MST edge weight must be finite", resource}};
                }
                if (i == 0 || weight < nearest.weight) {
                    nearest = {root, node, weight};
                }
                if (weight <= max_weight) {
                    root_edges.push_back({root, node, weight});
                }
            }
            if (root_edges.empty()) {
                root_edges.push_back(nearest);
            }
            std::ranges::sort(root_edges, {}, &edge_t::weight);

            boost::disjoint_sets_with_storage<> components(count + 1);
            auto offline = edges_.begin();
            auto online = root_edges.begin();
            size_t selected = 0;
            while (selected < count && (offline != edges_.end() || online != root_edges.end())) {
                const bool take_online =
                    offline == edges_.end() || (online != root_edges.end() && online->weight <= offline->weight);
                const auto& edge = take_online ? *online++ : *offline++;
                const auto first = components.find_set(static_cast<size_t>(edge.u));
                const auto second = components.find_set(static_cast<size_t>(edge.v));
                if (first == second) {
                    continue;
                }
                components.link(first, second);
                tree[static_cast<size_t>(edge.u)].push_back(edge.v);
                tree[static_cast<size_t>(edge.v)].push_back(edge.u);
                ++selected;
            }
        }

        std::pmr::vector<window_order_entry_t> order(resource);
        order.reserve(count);
        std::pmr::vector<std::pair<node_id_t, node_id_t>> stack(resource);
        stack.emplace_back(root, entrypoint_parent);
        while (!stack.empty()) {
            const auto [node, parent] = stack.back();
            stack.pop_back();
            const auto& neighbors = tree[static_cast<size_t>(node)];
            if (node != root) {
                order.push_back({node, parent == root ? entrypoint_parent : parent, neighbors.size() - 1});
            }
            for (auto it = neighbors.rbegin(); it != neighbors.rend(); ++it) {
                if (*it != parent) {
                    stack.emplace_back(*it, node);
                }
            }
        }
        return order;
    }

} // namespace services::index
