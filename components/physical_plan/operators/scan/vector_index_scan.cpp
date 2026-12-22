#include "vector_index_scan.hpp"
#include "guard_chunk.hpp"

#include <array>
#include <components/logical_plan/node_limit.hpp>
#include <components/table/row_id_batch.hpp>
#include <core/executor.hpp>
#include <services/disk/manager_disk.hpp>
#include <services/index/manager_index.hpp>
#include <utility>

namespace components::operators {

    vector_index_scan::vector_index_scan(std::pmr::memory_resource* resource,
                                         log_t log,
                                         catalog::oid_t table_oid,
                                         const expressions::key_t& key,
                                         core::parameter_id_t query,
                                         core::parameter_id_t radius,
                                         size_t search_width,
                                         std::vector<size_t> projected_cols)
        : read_only_operator_t(resource, log, operator_type::vector_index_scan)
        , table_oid_(table_oid)
        , key_(key, resource)
        , query_(query)
        , radius_(radius)
        , search_width_(search_width)
        , projected_cols_(std::move(projected_cols)) {}

    actor_zeta::unique_future<core::error_t> vector_index_scan::open_search(pipeline::context_t* ctx) {
        if (ctx->parameters.is_null(query_) || ctx->parameters.is_null(radius_)) {
            co_return core::error_t::no_error();
        }
        const auto& bound = ctx->parameters.at(radius_);
        const double radius = bound.get_value<double>(0);
        if (radius < 0) {
            co_return core::error_t::no_error();
        }

        const auto& embedding = ctx->parameters.at(query_);
        const auto& type = embedding.type();
        if (type.type() != types::logical_type::ARRAY || type.child_type().type() != types::logical_type::FLOAT) {
            co_return core::error_t{core::error_code_t::datatype_mismatch,
                                    std::pmr::string{"Vector search requires a FLOAT array", resource_}};
        }
        const auto dimension = type.extension_as<types::array_logical_type_extension>()->size();
        std::pmr::vector<float> query(resource_);
        query.reserve(dimension);
        for (size_t coordinate = 0; coordinate < dimension; ++coordinate) {
            const std::array<size_t, 1> path{coordinate};
            const auto element = embedding.resolve_nested_element(0, path, 0);
            if (element.is_null) {
                co_return core::error_t::no_error();
            }
            query.push_back(element.leaf->data<float>()[element.index]);
        }

        if (ctx->index_address == actor_zeta::address_t::empty_address()) {
            co_return core::error_t{core::error_code_t::internal_error,
                                    std::pmr::string{"Vector search requires an index service", resource_}};
        }
        auto hold_request = actor_zeta::otterbrix::send(ctx->disk_address,
                                                        &services::disk::manager_disk_t::storage_open_scan_hold,
                                                        ctx->session,
                                                        table_oid_);
        auto hold = co_await std::move(hold_request.second);
        if (hold.has_error()) {
            co_return hold.error();
        }
        hold_id_ = hold.value();
        auto search_request = actor_zeta::otterbrix::send(ctx->index_address,
                                                          &services::index::manager_index_t::search_within_radius,
                                                          table_oid_,
                                                          index::keys_base_storage_t{{key_}},
                                                          std::move(query),
                                                          radius,
                                                          search_width_);
        auto matched = co_await std::move(search_request.second);
        if (matched.has_error()) {
            co_return matched.error();
        }
        if (matched.value().row_ids.empty()) {
            co_return core::error_t::no_error();
        }
        co_return co_await fetch_rows(ctx, matched.value().row_ids, matched.value().built_compact_epoch);
    }

    actor_zeta::unique_future<core::error_t> vector_index_scan::fetch_rows(pipeline::context_t* ctx,
                                                                           std::span<const int64_t> row_ids,
                                                                           uint64_t built_compact_epoch) {
        auto fetch_request = actor_zeta::otterbrix::send(ctx->disk_address,
                                                         &services::disk::manager_disk_t::storage_fetch,
                                                         ctx->session,
                                                         table_oid_,
                                                         table::make_row_id_batch(resource_, row_ids),
                                                         projected_cols_,
                                                         ctx->txn,
                                                         table::fetch_visibility_t::SNAPSHOT,
                                                         logical_plan::row_cap_t::uncapped().to_disk(),
                                                         built_compact_epoch);
        auto rows = co_await std::move(fetch_request.second);
        if (rows.has_error()) {
            co_return rows.error();
        }
        chunks_ = std::move(rows.value());
        co_return core::error_t::no_error();
    }

    actor_zeta::unique_future<core::result_wrapper_t<std::optional<vector::data_chunk_t>>>
    vector_index_scan::source_next(pipeline::context_t* ctx) {
        if (!started_) {
            started_ = true;
            auto types_request = actor_zeta::otterbrix::send(ctx->disk_address,
                                                             &services::disk::manager_disk_t::storage_types,
                                                             ctx->session,
                                                             table_oid_);
            auto types = co_await std::move(types_request.second);
            if (types.has_error()) {
                set_error(types.error());
                mark_failed();
                co_return types.error();
            }
            auto error = co_await open_search(ctx);
            co_await release_cursor(ctx);
            if (error.contains_error()) {
                set_error(error);
                mark_failed();
                co_return error;
            }
            if (chunks_.empty()) {
                co_return make_guard_chunk(resource_, types.value(), projected_cols_);
            }
        }
        if (position_ < chunks_.size()) {
            co_return std::move(chunks_[position_++]);
        }
        co_return std::nullopt;
    }

    actor_zeta::unique_future<void> vector_index_scan::release_cursor(pipeline::context_t* ctx) {
        if (const auto id = std::exchange(hold_id_, uint64_t{0})) {
            auto close_request = actor_zeta::otterbrix::send(ctx->disk_address,
                                                             &services::disk::manager_disk_t::storage_close_cursor,
                                                             ctx->session,
                                                             table_oid_,
                                                             id);
            co_await std::move(close_request.second);
        }
    }

    void vector_index_scan::reset_pipeline_state() noexcept {
        started_ = false;
        chunks_.clear();
        position_ = 0;
    }

} // namespace components::operators
