#pragma once

#include <core/result_wrapper.hpp>
#include <faiss/IndexNSG.h>

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>

namespace services::index {

    class nsg_index_t final {
    public:
        using node_id_t = int32_t;

        nsg_index_t(std::pmr::memory_resource* resource, int dimension, int max_neighbors = 32);
        ~nsg_index_t() = default;

        nsg_index_t(const nsg_index_t&) = delete;
        nsg_index_t& operator=(const nsg_index_t&) = delete;

        [[nodiscard]] core::error_t build(std::span<const float> vectors);

        [[nodiscard]] size_t size() const noexcept;
        [[nodiscard]] size_t dimension() const noexcept;

        [[nodiscard]] core::result_wrapper_t<std::span<const float>> get_vector(node_id_t node) const;
        [[nodiscard]] core::result_wrapper_t<std::span<const node_id_t>> get_neighbors(node_id_t node) const;
        [[nodiscard]] core::result_wrapper_t<node_id_t> entrypoint() const;

        [[nodiscard]] core::result_wrapper_t<std::pmr::vector<node_id_t>>
        search_within_radius(std::span<const float> query_vec,
                             double radius,
                             size_t search_width,
                             std::span<const node_id_t> parent_window = {}) const;

    private:
        struct candidate_t {
            node_id_t node{};
            float dist{};
        };

        core::result_wrapper_t<float> get_l2_sqr_distance(std::span<const float> query_vec, node_id_t v) const;
        std::pmr::memory_resource* resource_;
        faiss::IndexNSGFlat index_;
    };

} // namespace services::index
