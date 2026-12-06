#include "nsg_index.hpp"

#include <faiss/impl/FaissException.h>

#include <exception>
#include <limits>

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

    core::result_wrapper_t<std::span<const float>> nsg_index_t::get_vector(vertex_id_t vertex) const {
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

    core::result_wrapper_t<std::span<const nsg_index_t::vertex_id_t>>
    nsg_index_t::get_neighbors(vertex_id_t vertex) const {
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
        return std::span<const vertex_id_t>{neighbors, count};
    }

    core::result_wrapper_t<nsg_index_t::vertex_id_t> nsg_index_t::entrypoint() const {
        if (!index_.is_built) {
            return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                 std::pmr::string{"NSG index is not built", resource_}};
        }
        return index_.nsg.enterpoint;
    }

} // namespace services::index
