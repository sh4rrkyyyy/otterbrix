#include "integration_fixture_path.hpp"
#include "test_config.hpp"

#include <services/disk/agent_disk.hpp>
#include <services/index/manager_index.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

    using components::cursor::cursor_t_ptr;
    using pair_t = std::pair<int64_t, int64_t>;

    cursor_t_ptr exec_ok(otterbrix::wrapper_dispatcher_t* dispatcher, const std::string& sql) {
        INFO(sql);
        auto cur = test_helpers::exec(dispatcher, sql);
        REQUIRE(cur);
        INFO(cur->get_error().what);
        REQUIRE(cur->is_success());
        return cur;
    }

    void create_and_fill_table(otterbrix::wrapper_dispatcher_t* dispatcher,
                               const std::string& table,
                               int64_t count,
                               int64_t first_id) {
        exec_ok(dispatcher, "CREATE TABLE " + table + " (id BIGINT, embedding FLOAT[2], category BIGINT);");
        std::ostringstream sql;
        sql << "INSERT INTO " << table << " VALUES ";
        for (int64_t i = 0; i < count; ++i) {
            if (i != 0) {
                sql << ", ";
            }
            sql << "(" << first_id + i << ", ARRAY[" << i << ".0, 0.0], " << (i % 2 == 0 ? 5 : 6) << ")";
        }
        sql << ";";
        exec_ok(dispatcher, sql.str());
    }

    void require_index_join(otterbrix::wrapper_dispatcher_t* dispatcher, const std::string& query) {
        auto plan = exec_ok(dispatcher, "EXPLAIN " + query);
        std::string text;
        for (uint64_t row = 0; row < plan->size(); ++row) {
            auto cell = plan->get<std::string_view>(0, row);
            REQUIRE_FALSE(cell.has_error());
            text.append(cell.value());
            text += '\n';
        }
        INFO(text);
        REQUIRE(text.find("Index Join") != std::string::npos);
    }

    void require_pairs(const cursor_t_ptr& cur, std::vector<pair_t> expected) {
        REQUIRE(cur->column_count() == 2);
        REQUIRE(cur->size() == expected.size());
        std::vector<pair_t> actual;
        actual.reserve(cur->size());
        for (uint64_t row = 0; row < cur->size(); ++row) {
            auto left = cur->get<int64_t>(0, row);
            auto right = cur->get<int64_t>(1, row);
            REQUIRE_FALSE(left.has_error());
            REQUIRE_FALSE(right.has_error());
            actual.emplace_back(left.value(), right.value());
        }
        REQUIRE(std::is_permutation(actual.begin(), actual.end(), expected.begin(), expected.end()));
    }

} // namespace

TEST_CASE("integration::index_join::basic") {
    auto config = test_create_config(integration_fixture_path("test_index_join/basic"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.a (id BIGINT, embedding FLOAT[2]);");
    exec_ok(dispatcher,
            "INSERT INTO db.a VALUES "
            "(1, ARRAY[0.0, 0.0]), (2, ARRAY[10000.0, 0.0]), (3, ARRAY[10.0, 0.0]);");
    create_and_fill_table(dispatcher, "db.b", 128, 1000);
    exec_ok(dispatcher, "CREATE INDEX b_nsg ON db.b USING nsg (embedding);");

    const std::string query = "SELECT a.id, b.id FROM db.a AS a JOIN db.b AS b "
                              "ON l2_distance(a.embedding, b.embedding) <= 200.0;";
    require_index_join(dispatcher, query);

    services::index::reset_index_agent_reads();
    auto cur = exec_ok(dispatcher, query);
    REQUIRE(services::index::index_agent_reads() == 3);

    std::vector<pair_t> expected;
    for (int64_t i = 0; i < 128; ++i) {
        expected.emplace_back(1, 1000 + i);
        expected.emplace_back(3, 1000 + i);
    }
    require_pairs(cur, std::move(expected));
}

TEST_CASE("integration::index_join::side_selection") {
    auto config = test_create_config(integration_fixture_path("test_index_join/side_selection"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    create_and_fill_table(dispatcher, "db.a", 256, 1000);
    create_and_fill_table(dispatcher, "db.b", 128, 2000);
    exec_ok(dispatcher, "CREATE INDEX a_nsg ON db.a USING nsg (embedding);");

    SECTION("index_only_on_left") {}

    SECTION("indexes_on_both_sides") { exec_ok(dispatcher, "CREATE INDEX b_nsg ON db.b USING nsg (embedding);"); }

    const std::string query = "SELECT a.id, b.id FROM db.a AS a JOIN db.b AS b "
                              "ON l2_distance(a.embedding, b.embedding) <= 300.0;";
    require_index_join(dispatcher, query);

    services::index::reset_index_agent_reads();
    auto cur = exec_ok(dispatcher, query);
    REQUIRE(services::index::index_agent_reads() == 128);

    std::vector<pair_t> expected;
    expected.reserve(256 * 128);
    for (int64_t left = 0; left < 256; ++left) {
        for (int64_t right = 0; right < 128; ++right) {
            expected.emplace_back(1000 + left, 2000 + right);
        }
    }
    require_pairs(cur, std::move(expected));
}

TEST_CASE("integration::index_join::filters") {
    auto config = test_create_config(integration_fixture_path("test_index_join/filters"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.a (id BIGINT, embedding FLOAT[2], enabled BOOLEAN);");
    exec_ok(dispatcher,
            "INSERT INTO db.a VALUES "
            "(1, ARRAY[0.0, 0.0], true), (2, ARRAY[0.0, 0.0], false), (3, ARRAY[10.0, 0.0], true);");
    create_and_fill_table(dispatcher, "db.b", 128, 1000);
    exec_ok(dispatcher, "CREATE INDEX b_nsg ON db.b USING nsg (embedding);");

    const std::string query = "SELECT a.id, b.id FROM db.a AS a JOIN db.b AS b "
                              "ON l2_distance(a.embedding, b.embedding) <= 200.0 "
                              "WHERE a.enabled = true AND b.category = 5;";
    require_index_join(dispatcher, query);

    services::index::reset_index_agent_reads();
    services::disk::reset_disk_block_rows();
    auto cur = exec_ok(dispatcher, query);
    REQUIRE(services::index::index_agent_reads() == 2);
    REQUIRE(services::disk::disk_block_rows() == 2);

    std::vector<pair_t> expected;
    for (int64_t i = 0; i < 128; i += 2) {
        expected.emplace_back(1, 1000 + i);
        expected.emplace_back(3, 1000 + i);
    }
    require_pairs(cur, std::move(expected));
}
