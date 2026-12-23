#include "operator_index_join.hpp"

#include <components/context/subplan_runner.hpp>
#include <components/vector/vector_builders.hpp>

namespace components::operators {

    operator_index_join_t::operator_index_join_t(std::pmr::memory_resource* resource,
                                                 log_t log,
                                                 size_t probe_column,
                                                 core::parameter_id_t key_parameter,
                                                 const std::pmr::vector<types::complex_logical_type>& left_types,
                                                 const std::pmr::vector<types::complex_logical_type>& right_types,
                                                 bool swapped)
        : read_only_operator_t(resource, log, operator_type::join)
        , probe_column_(probe_column)
        , key_parameter_(key_parameter)
        , res_types_(resource)
        , builder_(resource, res_types_, indices_left_, indices_right_) {
        join_detail::compute_join_layout(left_types, right_types, swapped, res_types_, indices_left_, indices_right_);
    }

    actor_zeta::unique_future<core::error_t>
    operator_index_join_t::push(pipeline::context_t* ctx, vector::data_chunk_t&& input, chunks_vector_t& out) {
        if (input.size() == 0) {
            return actor_zeta::make_ready_future(resource(), core::error_t::no_error());
        }

        return probe_batch_(ctx, input, out);
    }

    actor_zeta::unique_future<core::error_t> operator_index_join_t::probe_batch_(pipeline::context_t* ctx,
                                                                                 const vector::data_chunk_t& probe,
                                                                                 chunks_vector_t& out) {
        if (!inner_ || !ctx->runner) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"Index join requires an inner plan and a subplan runner", resource_}};
        }

        const auto& probe_keys = probe.data[probe_column_];
        builder_.set_output(&out);

        for (size_t row = 0; row < probe.size(); ++row) {
            if (probe_keys.is_null(row)) {
                continue;
            }

            ctx->parameters.set_cell(key_parameter_, probe_keys, row);
            reset_subtree(inner_);
            auto fetched = co_await ctx->runner->run_subplan(inner_, ctx);
            if (fetched.has_error()) {
                co_return fetched.error();
            }

            for (auto const& chunk : fetched.value()) {
                for (size_t i = 0; i < chunk.size(); ++i) {
                    builder_.emit_matched(probe, row, chunk, i);
                }
            }
            builder_.gather();
        }
        co_return core::error_t::no_error();
    }

    core::error_t operator_index_join_t::finalize(pipeline::context_t*, chunks_vector_t& out) {
        builder_.set_output(&out);
        builder_.flush();
        if (!builder_.emitted()) {
            vector::data_chunk_t empty(resource_, res_types_, 0);
            empty.set_cardinality(0);
            out.emplace_back(std::move(empty));
        }
        return core::error_t::no_error();
    }

    void operator_index_join_t::reset_subtree(const operator_ptr& op) {
        if (!op) {
            return;
        }
        op->reset_for_reuse();
        op->reset_pipeline_state();
        reset_subtree(op->left());
        reset_subtree(op->right());
    }

    void operator_index_join_t::reset_pipeline_state() noexcept { builder_.reset(); }

    std::pmr::string operator_index_join_t::explain_label_impl() const {
        return std::pmr::string{"Index Join", resource_};
    }

    void operator_index_join_t::explain_impl(const explain_sink& s) const {
        explain_begin(s, catalog::INVALID_OID);
        if (left_) {
            left_->explain(s);
        }
        if (inner_) {
            inner_->explain(s);
        }
        s.end();
    }

} // namespace components::operators
