#include "nsg_index_agent.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace services::index {
    core::result_wrapper_t<nsg_index_agent_t::agent_ptr_t>
    nsg_index_agent_t::create(std::pmr::memory_resource* resource,
                              components::catalog::oid_t table_oid,
                              int max_neighbors) {
        return actor_zeta::spawn<nsg_index_agent_t>(resource, table_oid, max_neighbors);
    }

    nsg_index_agent_t::nsg_index_agent_t(std::pmr::memory_resource* resource,
                                         components::catalog::oid_t table_oid,
                                         int max_neighbors)
        : actor_zeta::basic_actor<nsg_index_agent_t>(resource)
        , table_oid_(table_oid)
        , max_neighbors_(max_neighbors)
        , coordinates_(resource)
        , row_ids_(resource) {}

    auto nsg_index_agent_t::make_type() const noexcept -> const char* { return "nsg_index_agent"; }

    actor_zeta::behavior_t nsg_index_agent_t::behavior(actor_zeta::mailbox::message* msg) {
        switch (msg->command()) {
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::drop>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::drop, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::clear>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::clear, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::stage_inserts>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::stage_inserts, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::stage_deletes>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::stage_deletes, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::commit_inserts>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::commit_inserts, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::commit_deletes>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::commit_deletes, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::revert_inserts>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::revert_inserts, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::revert_deletes>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::revert_deletes, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::read_rows>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::read_rows, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::force_flush>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::force_flush, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::search_within_radius>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::search_within_radius, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::get_entrypoint_vector>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::get_entrypoint_vector, msg);
                break;
            case actor_zeta::msg_id<nsg_index_agent_t, &nsg_index_agent_t::get_window_order>:
                co_await actor_zeta::dispatch(this, &nsg_index_agent_t::get_window_order, msg);
                break;
            default:
                break;
        }
    }

    nsg_index_agent_t::unique_future<core::error_t>
    nsg_index_agent_t::stage_inserts(session_id_t, uint64_t, key_batch_t values) {
        using components::types::array_logical_type_extension;
        using components::types::logical_type;

        if (is_dropped_) {
            co_return dropped_error();
        }
        if (index_) {
            co_return core::error_t{core::error_code_t::unimplemented_yet,
                                    std::pmr::string{"NSG modifications are not supported", resource()}};
        }

        size_t dimension = dimension_;
        for (const auto& [vec, _] : values.keys) {
            const auto& type = vec.type();
            if (type.type() == logical_type::NA) {
                continue;
            }
            if (type.type() != logical_type::ARRAY || type.child_type().type() != logical_type::FLOAT) {
                co_return core::error_t{core::error_code_t::invalid_parameter,
                                        std::pmr::string{"NSG requires FLOAT arrays", resource()}};
            }
            const auto array_size = type.extension_as<array_logical_type_extension>()->size();
            if (array_size == 0 || array_size > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                co_return core::error_t{core::error_code_t::invalid_parameter,
                                        std::pmr::string{"NSG array dimension is out of range", resource()}};
            }
            if (dimension == 0) {
                dimension = static_cast<size_t>(array_size);
            }
            if (array_size != dimension) {
                co_return core::error_t{core::error_code_t::invalid_parameter,
                                        std::pmr::string{"NSG array dimension must match the index", resource()}};
            }
        }

        std::pmr::vector<float> coordinates(resource());
        std::pmr::vector<int64_t> row_ids(resource());
        size_t offset = 0;
        for (const auto& [vec, size] : values.keys) {
            if (vec.type().type() == logical_type::NA) {
                offset += size;
                continue;
            }
            for (size_t row = 0; row < size; ++row) {
                if (vec.is_null(row)) {
                    continue;
                }
                const auto start = coordinates.size();
                bool has_null = false;
                for (size_t coordinate = 0; coordinate < dimension; ++coordinate) {
                    const std::array<size_t, 1> path{coordinate};
                    const auto element = vec.resolve_nested_element(row, path, 0);
                    if (element.is_null) {
                        has_null = true;
                        break;
                    }
                    const float value = element.leaf->data<float>()[element.index];
                    if (!std::isfinite(value)) {
                        co_return core::error_t{core::error_code_t::invalid_parameter,
                                                std::pmr::string{"NSG coordinates must be finite", resource()}};
                    }
                    coordinates.push_back(value);
                }
                if (has_null) {
                    coordinates.resize(start);
                    continue;
                }
                row_ids.push_back(values.ids[offset + row]);
            }
            offset += size;
        }

        coordinates_.reserve(coordinates_.size() + coordinates.size());
        row_ids_.reserve(row_ids_.size() + row_ids.size());
        coordinates_.insert(coordinates_.end(), coordinates.begin(), coordinates.end());
        row_ids_.insert(row_ids_.end(), row_ids.begin(), row_ids.end());
        dimension_ = dimension;
        co_return core::error_t::no_error();
    }

    core::error_t nsg_index_agent_t::finish_build() {
        if (dimension_ == 0) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"NSG build requires typed array data", resource()}};
        }
        index_.emplace(resource(), static_cast<int>(dimension_), max_neighbors_);
        if (auto error = index_->build(coordinates_); error.contains_error()) {
            index_.reset();
            return error;
        }

        // Faiss owns a copy of the coordinates; release the build buffer.
        std::pmr::vector<float> empty(resource());
        coordinates_.swap(empty);
        return core::error_t::no_error();
    }
    core::error_t nsg_index_agent_t::dropped_error() const {
        return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                             std::pmr::string{"NSG index has been dropped", resource()}};
    }

    void nsg_index_agent_t::clear_data() {
        mst_.reset();
        index_.reset();
        dimension_ = 0;
        std::pmr::vector<float> coordinates(resource());
        coordinates_.swap(coordinates);
        std::pmr::vector<int64_t> row_ids(resource());
        row_ids_.swap(row_ids);
    }

    nsg_index_agent_t::unique_future<void> nsg_index_agent_t::drop(session_id_t) {
        clear_data();
        is_dropped_ = true;
        co_return;
    }

    nsg_index_agent_t::unique_future<core::error_t> nsg_index_agent_t::clear(session_id_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        clear_data();
        co_return core::error_t::no_error();
    }

    nsg_index_agent_t::unique_future<core::error_t>
    nsg_index_agent_t::stage_deletes(session_id_t, uint64_t, key_batch_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        co_return core::error_t{core::error_code_t::unimplemented_yet,
                                std::pmr::string{"NSG deletions are not supported", resource()}};
    }

    nsg_index_agent_t::unique_future<core::error_t>
    nsg_index_agent_t::commit_inserts(session_id_t, uint64_t, uint64_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        if (index_) {
            co_return core::error_t::no_error();
        }
        co_return finish_build();
    }

    nsg_index_agent_t::unique_future<core::error_t>
    nsg_index_agent_t::commit_deletes(session_id_t, uint64_t, uint64_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        co_return core::error_t{core::error_code_t::unimplemented_yet,
                                std::pmr::string{"NSG deletions are not supported", resource()}};
    }

    nsg_index_agent_t::unique_future<core::error_t> nsg_index_agent_t::revert_inserts(session_id_t, uint64_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        if (!index_) {
            clear_data();
        }
        co_return core::error_t::no_error();
    }

    nsg_index_agent_t::unique_future<core::error_t> nsg_index_agent_t::revert_deletes(session_id_t, uint64_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        co_return core::error_t::no_error();
    }

    nsg_index_agent_t::unique_future<core::result_wrapper_t<std::pmr::vector<int64_t>>>
    nsg_index_agent_t::read_rows(session_id_t,
                                 components::expressions::compare_type,
                                 components::vector::vector_t,
                                 uint64_t,
                                 bool) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        co_return core::error_t{core::error_code_t::unimplemented_yet,
                                std::pmr::string{"NSG scalar search is not supported", resource()}};
    }

    nsg_index_agent_t::unique_future<core::error_t> nsg_index_agent_t::force_flush(session_id_t) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        co_return core::error_t::no_error();
    }

    nsg_index_agent_t::unique_future<core::result_wrapper_t<std::pmr::vector<int64_t>>>
    nsg_index_agent_t::search_within_radius(std::pmr::vector<float> query, double radius, size_t search_width) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        if (!index_) {
            co_return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                    std::pmr::string{"NSG index is not built", resource()}};
        }
        auto const window_nodes = index_->search_within_radius(query, radius, search_width);
        if (window_nodes.has_error()) {
            co_return window_nodes.error();
        }
        std::pmr::vector<int64_t> res(resource());
        res.reserve(window_nodes.value().size());
        for (auto node : window_nodes.value()) {
            res.push_back(row_ids_[static_cast<size_t>(node)]);
        }
        co_return res;
    }

    nsg_index_agent_t::unique_future<core::result_wrapper_t<std::pmr::vector<float>>>
    nsg_index_agent_t::get_entrypoint_vector() {
        if (is_dropped_) {
            co_return dropped_error();
        }
        if (!index_) {
            co_return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                    std::pmr::string{"NSG index is not built", resource()}};
        }
        const auto entrypoint = index_->entrypoint();
        if (entrypoint.has_error()) {
            co_return entrypoint.error();
        }
        const auto coordinates = index_->get_vector(entrypoint.value());
        if (coordinates.has_error()) {
            co_return coordinates.error();
        }
        const auto values = coordinates.value();
        co_return std::pmr::vector<float>(values.begin(), values.end(), resource());
    }

    nsg_index_agent_t::unique_future<core::result_wrapper_t<std::pmr::vector<mst_t::window_order_entry_t>>>
    nsg_index_agent_t::get_window_order(std::pmr::vector<float> entrypoint) {
        if (is_dropped_) {
            co_return dropped_error();
        }
        if (!index_) {
            co_return core::error_t{core::error_code_t::object_not_in_prerequisite_state,
                                    std::pmr::string{"NSG index is not built", resource()}};
        }
        if (!mst_) {
            mst_t mst(resource());
            if (auto error = mst.build(*index_); error.contains_error()) {
                co_return error;
            }
            mst_.emplace(std::move(mst));
        }
        co_return mst_->build_window_order(*index_, entrypoint);
    }

} // namespace services::index
