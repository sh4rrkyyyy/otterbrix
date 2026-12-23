#pragma once

#include <components/physical_plan/operators/join_utils.hpp>
#include <components/physical_plan/operators/operator.hpp>
#include <core/parameter_id.hpp>

#include <cstddef>
#include <utility>

namespace components::operators {

    class operator_index_join_t final : public read_only_operator_t {
    public:
        operator_index_join_t(std::pmr::memory_resource* resource,
                              log_t log,
                              size_t probe_column,
                              core::parameter_id_t key_parameter,
                              const std::pmr::vector<types::complex_logical_type>& left_types,
                              const std::pmr::vector<types::complex_logical_type>& right_types,
                              bool swapped = false);

        void set_inner(operator_ptr inner) noexcept { inner_ = std::move(inner); }

        [[nodiscard]] actor_zeta::unique_future<core::error_t>
        push(pipeline::context_t* ctx, vector::data_chunk_t&& input, chunks_vector_t& out) override;

        [[nodiscard]] core::error_t finalize(pipeline::context_t* ctx, chunks_vector_t& out) override;

        void reset_pipeline_state() noexcept override;

    private:
        std::pmr::string explain_label_impl() const override;
        void explain_impl(const explain_sink& s) const override;

        actor_zeta::unique_future<core::error_t>
        probe_batch_(pipeline::context_t* ctx, const vector::data_chunk_t& probe, chunks_vector_t& out);

        static void reset_subtree(const operator_ptr& op);

        size_t probe_column_;
        core::parameter_id_t key_parameter_;
        operator_ptr inner_;
        std::pmr::vector<types::complex_logical_type> res_types_;
        std::vector<size_t> indices_left_;
        std::vector<size_t> indices_right_;
        join_detail::join_builder builder_;
    };

} // namespace components::operators
