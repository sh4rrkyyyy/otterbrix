#pragma once

#include "index_agent_contract.hpp"
#include "mst.hpp"
#include "nsg_index.hpp"

#include <actor-zeta.hpp>
#include <actor-zeta/actor/dispatch_traits.hpp>
#include <actor-zeta/detail/behavior_t.hpp>
#include <actor-zeta/detail/future.hpp>

#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <vector>

namespace services::index {

    class nsg_index_agent_t final : public actor_zeta::basic_actor<nsg_index_agent_t> {
        using session_id_t = index_agent_contract::session_id_t;

    public:
        template<typename T>
        using unique_future = actor_zeta::unique_future<T>;

        using agent_ptr_t = std::unique_ptr<nsg_index_agent_t, actor_zeta::pmr::deleter_t>;

        static constexpr components::logical_plan::index_type index_type_v = components::logical_plan::index_type::nsg;
        static constexpr bool supports_ordered_probe_v = false;

        [[nodiscard]] static core::result_wrapper_t<agent_ptr_t>
        create(std::pmr::memory_resource* resource, components::catalog::oid_t table_oid, int max_neighbors = 32);

        nsg_index_agent_t(std::pmr::memory_resource* resource,
                          components::catalog::oid_t table_oid,
                          int max_neighbors = 32);

        [[nodiscard]] components::catalog::oid_t table_oid() const noexcept { return table_oid_; }

        unique_future<void> drop(session_id_t session);
        unique_future<core::error_t> clear(session_id_t session);
        unique_future<core::error_t> stage_inserts(session_id_t session, uint64_t txn_id, key_batch_t values);
        unique_future<core::error_t> stage_deletes(session_id_t session, uint64_t txn_id, key_batch_t values);
        unique_future<core::error_t> commit_inserts(session_id_t session, uint64_t txn_id, uint64_t commit_id);
        unique_future<core::error_t> commit_deletes(session_id_t session, uint64_t txn_id, uint64_t commit_id);
        unique_future<core::error_t> revert_inserts(session_id_t session, uint64_t txn_id);
        unique_future<core::error_t> revert_deletes(session_id_t session, uint64_t txn_id);
        unique_future<core::result_wrapper_t<std::pmr::vector<int64_t>>>
        read_rows(session_id_t session,
                  components::expressions::compare_type compare,
                  components::vector::vector_t key,
                  uint64_t txn_id,
                  bool hides_own_deletes);
        unique_future<core::error_t> force_flush(session_id_t session);

        unique_future<core::result_wrapper_t<std::pmr::vector<int64_t>>>
        search_within_radius(std::pmr::vector<float> query, double radius, size_t search_width);

        unique_future<core::result_wrapper_t<std::pmr::vector<float>>> get_entrypoint_vector();
        unique_future<core::result_wrapper_t<std::pmr::vector<mst_t::window_order_entry_t>>>
        get_window_order(std::pmr::vector<float> entrypoint);

        using contract_dispatch_traits = actor_zeta::implements<index_agent_contract,
                                                                &nsg_index_agent_t::drop,
                                                                &nsg_index_agent_t::clear,
                                                                &nsg_index_agent_t::stage_inserts,
                                                                &nsg_index_agent_t::stage_deletes,
                                                                &nsg_index_agent_t::commit_inserts,
                                                                &nsg_index_agent_t::commit_deletes,
                                                                &nsg_index_agent_t::revert_inserts,
                                                                &nsg_index_agent_t::revert_deletes,
                                                                &nsg_index_agent_t::read_rows,
                                                                &nsg_index_agent_t::force_flush>;

        // TODO: make new contract for graph index
        struct dispatch_traits : contract_dispatch_traits {
        private:
            template<typename... Methods>
            static auto append(actor_zeta::type_traits::type_list<Methods...>)
                -> actor_zeta::type_traits::type_list<Methods...,
                                                      actor_zeta::method<&nsg_index_agent_t::search_within_radius>,
                                                      actor_zeta::method<&nsg_index_agent_t::get_entrypoint_vector>,
                                                      actor_zeta::method<&nsg_index_agent_t::get_window_order>>;

        public:
            using methods = decltype(append(contract_dispatch_traits::methods{}));
        };

        auto make_type() const noexcept -> const char*;
        actor_zeta::behavior_t behavior(actor_zeta::mailbox::message* msg);

    private:
        void clear_data();
        core::error_t dropped_error() const;
        core::error_t finish_build();

        components::catalog::oid_t table_oid_;
        bool is_dropped_{false};
        // Created in finish_build after collecting the input.
        std::optional<nsg_index_t> index_;
        // Set from the first typed array in stage_inserts.
        size_t dimension_{0};
        int max_neighbors_;
        std::pmr::vector<float> coordinates_;
        std::pmr::vector<int64_t> row_ids_;
        // Offline MST, built once during the first SimJoin on this index.
        std::optional<mst_t> mst_;
    };

    static_assert(index_agent_impl<nsg_index_agent_t>);

    using nsg_index_agent_ptr = nsg_index_agent_t::agent_ptr_t;

} // namespace services::index
