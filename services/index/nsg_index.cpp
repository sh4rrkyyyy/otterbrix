#include "nsg_index.hpp"

#include <algorithm>
#include <boost/container/flat_set.hpp>

#include <faiss/impl/FaissException.h>
#include <faiss/utils/distances.h>

#include <exception>
#include <functional>
#include <limits>
#include <queue>

namespace services::index {

    nsg_index_t::nsg_index_t(std::pmr::memory_resource* resource, int dimension, int max_neighbors)
        : resource_(resource)
        , index_(dimension, max_neighbors, faiss::METRIC_L2) {}

    core::error_t nsg_index_t::build(std::span<const float> vectors) {
        if (index_.is_built) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is already built", resource_}};
        }
        if (index_.d <= 0 || index_.nsg.R <= 0) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG dimension and neighbor limit must be positive", resource_}};
        }
        if (vectors.empty() || vectors.size() % dimension() != 0) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG input must contain complete vectors", resource_}};
        }

        const size_t count = vectors.size() / dimension();
        if (count > static_cast<size_t>(std::numeric_limits<int>::max()) / static_cast<size_t>(index_.nsg.R)) {
            return core::error_t{core::error_code_t::program_limit_exceeded,
                                 std::pmr::string{"NSG graph exceeds the supported size", resource_}};
        }
        if (count < static_cast<size_t>(index_.nsg.L)) {
            return core::error_t{
                core::error_code_t::invalid_parameter,
                std::pmr::string{"NSG construction search width exceeds the number of vectors", resource_}};
        }

        try {
            index_.add(static_cast<faiss::idx_t>(count), vectors.data());
        } catch (const std::exception& error) {
            index_.reset();
            return core::error_t{core::error_code_t::internal_error, std::pmr::string{error.what(), resource_}};
        }
        return core::error_t::no_error();
    }

    size_t nsg_index_t::size() const noexcept { return static_cast<size_t>(index_.ntotal); }

    size_t nsg_index_t::dimension() const noexcept { return static_cast<size_t>(index_.d); }

    core::result_wrapper_t<std::span<const float>> nsg_index_t::get_vector(node_id_t vertex) const {
        if (!index_.is_built) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is not built", resource_}};
        }
        if (vertex < 0 || static_cast<size_t>(vertex) >= size()) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG vertex is out of range", resource_}};
        }
        const auto* storage = static_cast<const faiss::IndexFlat*>(index_.storage);
        return std::span<const float>{storage->get_xb() + static_cast<size_t>(vertex) * dimension(), dimension()};
    }

    core::result_wrapper_t<std::span<const nsg_index_t::node_id_t>>
    nsg_index_t::get_neighbors(node_id_t vertex) const {
        if (!index_.is_built) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is not built", resource_}};
        }
        if (vertex < 0 || static_cast<size_t>(vertex) >= size()) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG vertex is out of range", resource_}};
        }
        const auto& graph = *index_.nsg.final_graph;
        const auto capacity = static_cast<size_t>(graph.K);
        const auto* neighbors = graph.data + static_cast<size_t>(vertex) * capacity;
        size_t count = 0;
        // -1 marks the first unused neighbor slot.
        for (; count < capacity && neighbors[count] >= 0; ++count) {
        }
        return std::span<const node_id_t>{neighbors, count};
    }

    core::result_wrapper_t<nsg_index_t::node_id_t> nsg_index_t::entrypoint() const {
        if (!index_.is_built) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is not built", resource_}};
        }
        return index_.nsg.enterpoint;
    }

    [[nodiscard]] core::result_wrapper_t<std::pmr::vector<nsg_index_t::node_id_t>>
    nsg_index_t::search_within_radius(std::span<const float> query_vec, double radius, size_t search_width) const {
        auto const cmp = [](candidate_t const& lhs, candidate_t const& rhs) { return lhs.dist < rhs.dist; };
        using allocator_t = std::pmr::polymorphic_allocator<candidate_t>;
        boost::container::flat_multiset<candidate_t, decltype(cmp), allocator_t> candidates(cmp,
                                                                                            allocator_t{resource_});
        std::pmr::vector<bool> visited(size(), false, resource_);

        if (auto ep = entrypoint(); ep.has_error()) {
            return ep.error();
        } else {
            auto const dist = get_l2_sqr_distance(query_vec, ep.value());
            if (dist.has_error()) {
                return dist.error();
            }
            candidates.emplace(ep.value(), dist.value());
        }

        auto const [v, dist] = *candidates.begin();
        if (dist > radius * radius) {
            visited[static_cast<size_t>(v)] = true;
            while (!candidates.empty()) {
                const auto [u, u_query_dist] = *candidates.begin();
                if (u_query_dist <= radius * radius) {
                    break;
                }
                candidates.erase(candidates.begin());
                auto const u_neighbors = get_neighbors(u);
                if (u_neighbors.has_error()) {
                    return u_neighbors.error();
                }
                for (auto v : u_neighbors.value()) {
                    if (visited[static_cast<size_t>(v)]) {
                        continue;
                    }
                    auto const v_query_dist = get_l2_sqr_distance(query_vec, v);
                    if (v_query_dist.has_error()) {
                        return v_query_dist.error();
                    }
                    if (v_query_dist.value() < u_query_dist) {
                        candidates.emplace(v, v_query_dist.value());
                        visited[static_cast<size_t>(v)] = true;
                    }
                }
                while (candidates.size() > search_width) {
                    candidates.erase(std::prev(candidates.end()));
                }
            }
        }

        std::pmr::vector<node_id_t> res(resource_);
        std::fill(visited.begin(), visited.end(), false);
        while (!candidates.empty()) {
            const auto [u, dist] = *candidates.begin();
            candidates.erase(candidates.begin());
            if (dist > radius * radius) {
                break;
            }
            res.push_back(u);
            visited[static_cast<size_t>(u)] = true;
        }

        std::queue<node_id_t, std::pmr::deque<node_id_t>> pending{
            std::pmr::deque<node_id_t>{res.begin(), res.end(), resource_}};

        while (!pending.empty()) {
            auto const u = pending.front();
            pending.pop();
            auto const u_neighbors = get_neighbors(u);
            if (u_neighbors.has_error()) {
                return u_neighbors.error();
            }
            for (auto v : u_neighbors.value()) {
                if (visited[static_cast<size_t>(v)]) {
                    continue;
                }
                auto const v_query_dist = get_l2_sqr_distance(query_vec, v);
                if (v_query_dist.has_error()) {
                    return v_query_dist.error();
                }
                visited[static_cast<size_t>(v)] = true;
                if (v_query_dist.value() <= radius * radius) {
                    pending.push(v);
                    res.push_back(v);
                }
            }
        }
        return res;
    }

    core::result_wrapper_t<float> nsg_index_t::get_l2_sqr_distance(std::span<const float> query_vec,
                                                                   node_id_t v) const {
        auto const vec = get_vector(v);
        if (vec.has_error()) {
            return vec.error();
        }
        return faiss::fvec_L2sqr(query_vec.data(), vec.value().data(), dimension());
    }

} // namespace services::index
