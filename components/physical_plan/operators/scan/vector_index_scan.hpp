#pragma once

#include <components/expressions/key.hpp>
#include <components/physical_plan/operators/operator.hpp>
#include <core/parameter_id.hpp>

namespace components::operators {

    class vector_index_scan final : public read_only_operator_t {
    public:
        vector_index_scan(std::pmr::memory_resource* resource,
                          log_t log,
                          catalog::oid_t table_oid,
                          const expressions::key_t& key,
                          core::parameter_id_t query,
                          core::parameter_id_t radius,
                          size_t search_width,
                          std::vector<size_t> projected_cols);

        [[nodiscard]] pipeline_role role() const noexcept override { return pipeline_role::source; }
        [[nodiscard]] actor_zeta::unique_future<core::result_wrapper_t<std::optional<vector::data_chunk_t>>>
        source_next(pipeline::context_t* ctx) override;

        [[nodiscard]] bool holds_open_cursor() const noexcept override { return hold_id_ != 0; }
        [[nodiscard]] actor_zeta::unique_future<void> release_cursor(pipeline::context_t* ctx) override;
        void reset_pipeline_state() noexcept override;

    private:
        void explain_impl(const explain_sink& s) const override {
            explain_begin(s, table_oid_);
            s.end();
        }

        actor_zeta::unique_future<core::error_t> open_search(pipeline::context_t* ctx);
        actor_zeta::unique_future<core::error_t>
        fetch_rows(pipeline::context_t* ctx, std::span<const int64_t> row_ids, uint64_t built_compact_epoch);

        catalog::oid_t table_oid_;
        expressions::key_t key_;
        core::parameter_id_t query_;
        core::parameter_id_t radius_;
        size_t search_width_;
        std::vector<size_t> projected_cols_;

        uint64_t hold_id_{0};
        bool started_{false};
        chunks_vector_t chunks_{resource_};
        size_t position_{0};
    };

} // namespace components::operators
