#include "integration_fixture_path.hpp"
#include "test_config.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdint>
#include <sstream>
#include <string>

using namespace components;

namespace {
    using test_helpers::exec;

    cursor::cursor_t_ptr exec_ok(otterbrix::wrapper_dispatcher_t* dispatcher, const std::string& sql) {
        INFO(sql);
        auto cur = exec(dispatcher, sql);
        REQUIRE(cur);
        INFO(cur->get_error().what);
        REQUIRE(cur->is_success());
        return cur;
    }

    void require_distance(const cursor::cursor_t_ptr& cur, uint64_t column, uint64_t row, double expected) {
        INFO("column = " << column << ", row = " << row);
        auto null = cur->is_null(column, row);
        REQUIRE_FALSE(null.has_error());
        REQUIRE_FALSE(null.value());
        auto value = cur->get<double>(column, row);
        REQUIRE_FALSE(value.has_error());
        REQUIRE(value.value() == Catch::Approx(expected));
    }

    void require_null(const cursor::cursor_t_ptr& cur, uint64_t column, uint64_t row) {
        INFO("column = " << column << ", row = " << row);
        auto null = cur->is_null(column, row);
        REQUIRE_FALSE(null.has_error());
        REQUIRE(null.value());
    }

} // namespace

TEST_CASE("integration::l2_distance::basic") {
    const std::string element_type = GENERATE("FLOAT", "DOUBLE");
    INFO(element_type);
    auto config = test_create_config(integration_fixture_path("test_l2_distance/basic"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.t (id BIGINT, a " + element_type + "[3], b " + element_type + "[3]);");
    exec_ok(dispatcher,
            "INSERT INTO db.t (id, a, b) VALUES "
            "(1, ARRAY[0.0,0.0,0.0], ARRAY[3.0,4.0,0.0]),"
            "(2, ARRAY[1.0,-2.0,3.0], ARRAY[1.0,-2.0,3.0]),"
            "(3, ARRAY[-1.0,-2.0,-3.0], ARRAY[2.0,2.0,-3.0]),"
            "(4, ARRAY[0.5,1.5,0.0], ARRAY[2.0,3.5,0.0]);");

    auto cur = exec_ok(dispatcher, "SELECT l2_distance(a, b), l2_distance(b, a) FROM db.t ORDER BY id;");
    REQUIRE(cur->size() == 4);
    REQUIRE(cur->column_count() == 2);
    REQUIRE(cur->chunks().front().data[0].type().type() == types::logical_type::DOUBLE);
    REQUIRE(cur->chunks().front().data[1].type().type() == types::logical_type::DOUBLE);

    const double expected[]{5.0, 0.0, 5.0, 2.5};
    for (uint64_t row = 0; row < cur->size(); ++row) {
        require_distance(cur, 0, row, expected[row]);
        require_distance(cur, 1, row, expected[row]);
    }
}

TEST_CASE("integration::l2_distance::arbitrary_dimension") {
    auto config = test_create_config(integration_fixture_path("test_l2_distance/arbitrary_dimension"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    for (const size_t dimension : {size_t{1}, size_t{2}, size_t{128}}) {
        INFO("dimension = " << dimension);
        const std::string table = "db.t" + std::to_string(dimension);
        const std::string type = "DOUBLE[" + std::to_string(dimension) + "]";
        exec_ok(dispatcher, "CREATE TABLE " + table + " (a " + type + ", b " + type + ");");

        std::ostringstream left, right;
        left << "ARRAY[";
        right << "ARRAY[";
        for (size_t i = 0; i < dimension; ++i) {
            if (i != 0) {
                left << ',';
                right << ',';
            }
            left << "0.0";
            right << (i + 1 == dimension ? "-7.5" : "0.0");
        }
        left << ']';
        right << ']';
        exec_ok(dispatcher, "INSERT INTO " + table + " (a, b) VALUES (" + left.str() + "," + right.str() + ");");

        auto cur = exec_ok(dispatcher, "SELECT l2_distance(a, b) FROM " + table + ";");
        REQUIRE(cur->size() == 1);
        REQUIRE(cur->chunks().front().data[0].type().type() == types::logical_type::DOUBLE);
        require_distance(cur, 0, 0, 7.5);
    }
}

TEST_CASE("integration::l2_distance::nulls") {
    auto config = test_create_config(integration_fixture_path("test_l2_distance/nulls"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.t (id BIGINT, a DOUBLE[3], b DOUBLE[3]);");
    exec_ok(dispatcher,
            "INSERT INTO db.t (id, a, b) VALUES "
            "(1, NULL, ARRAY[0.0,0.0,0.0]),"
            "(2, ARRAY[0.0,0.0,0.0], NULL),"
            "(3, NULL, NULL),"
            "(4, ARRAY[NULL,0.0,0.0], ARRAY[0.0,0.0,0.0]),"
            "(5, ARRAY[0.0,0.0,0.0], ARRAY[0.0,NULL,0.0]),"
            "(6, ARRAY[0.0,0.0,NULL], ARRAY[0.0,0.0,NULL]),"
            "(7, ARRAY[0.0,0.0,0.0], ARRAY[3.0,4.0,0.0]);");

    auto cur = exec_ok(dispatcher, "SELECT l2_distance(a, b) FROM db.t ORDER BY id;");
    REQUIRE(cur->size() == 7);
    REQUIRE(cur->chunks().front().data[0].type().type() == types::logical_type::DOUBLE);
    for (uint64_t row = 0; row < 6; ++row) {
        require_null(cur, 0, row);
    }

    require_distance(cur, 0, 6, 5.0);

    auto literals = exec_ok(dispatcher,
                            "SELECT l2_distance(NULL, a), l2_distance(b, NULL), l2_distance(NULL, NULL) "
                            "FROM db.t WHERE id = 7;");
    REQUIRE(literals->size() == 1);
    REQUIRE(literals->column_count() == 3);
    for (uint64_t column = 0; column < 3; ++column) {
        require_null(literals, column, 0);
    }
}

TEST_CASE("integration::l2_distance::invalid_arguments") {
    auto config = test_create_config(integration_fixture_path("test_l2_distance/invalid_arguments"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher,
            "CREATE TABLE db.t (a DOUBLE[2], b DOUBLE[3], ints INTEGER[2], items DOUBLE[], scalar DOUBLE);");
    exec_ok(dispatcher,
            "INSERT INTO db.t (a, b, ints, items, scalar) VALUES "
            "(ARRAY[0.0,0.0], ARRAY[0.0,0.0,0.0], ARRAY[1,2], ARRAY[0.0,0.0], 1.0);");

    auto valid = exec_ok(dispatcher, "SELECT l2_distance(a, a) FROM db.t;");
    REQUIRE(valid->size() == 1);
    require_distance(valid, 0, 0, 0.0);

    std::string sql;
    SECTION("different dimensions") { sql = "SELECT l2_distance(a, b) FROM db.t;"; }
    SECTION("integer elements") { sql = "SELECT l2_distance(ints, ints) FROM db.t;"; }
    SECTION("variable-length lists") { sql = "SELECT l2_distance(items, items) FROM db.t;"; }
    SECTION("scalar arguments") { sql = "SELECT l2_distance(scalar, scalar) FROM db.t;"; }
    SECTION("one argument") { sql = "SELECT l2_distance(a) FROM db.t;"; }
    SECTION("three arguments") { sql = "SELECT l2_distance(a, a, a) FROM db.t;"; }

    INFO(sql);
    auto cur = exec(dispatcher, sql);
    REQUIRE(cur);
    REQUIRE(cur->is_error());
}

TEST_CASE("integration::l2_distance::range_join") {
    auto config = test_create_config(integration_fixture_path("test_l2_distance/range_join"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.l (id BIGINT, embedding DOUBLE[3]);");
    exec_ok(dispatcher, "CREATE TABLE db.r (id BIGINT, embedding DOUBLE[3]);");
    exec_ok(dispatcher,
            "INSERT INTO db.l (id, embedding) VALUES "
            "(1, ARRAY[0.0,0.0,0.0]), (2, ARRAY[10.0,0.0,0.0]),"
            "(3, NULL), (4, ARRAY[0.0,NULL,0.0]);");
    exec_ok(dispatcher,
            "INSERT INTO db.r (id, embedding) VALUES "
            "(11, ARRAY[3.0,4.0,0.0]), (12, ARRAY[10.0,0.0,0.0]),"
            "(13, ARRAY[3.0,4.0,0.0]), (14, ARRAY[0.0,0.0,6.0]),"
            "(15, NULL), (16, ARRAY[NULL,0.0,0.0]);");

    auto cur = exec_ok(dispatcher,
                       "SELECT l.id, r.id FROM db.l AS l JOIN db.r AS r "
                       "ON l2_distance(l.embedding, r.embedding) <= 5.0 ORDER BY l.id, r.id;");
    REQUIRE(cur->size() == 3);
    REQUIRE(cur->column_count() == 2);

    const int64_t expected_left[]{1, 1, 2};
    const int64_t expected_right[]{11, 13, 12};
    for (uint64_t row = 0; row < cur->size(); ++row) {
        auto left_id = cur->get<int64_t>(0, row);
        auto right_id = cur->get<int64_t>(1, row);
        REQUIRE_FALSE(left_id.has_error());
        REQUIRE_FALSE(right_id.has_error());
        REQUIRE(left_id.value() == expected_left[row]);
        REQUIRE(right_id.value() == expected_right[row]);
    }

    auto zero = exec_ok(dispatcher,
                        "SELECT l.id, r.id FROM db.l AS l JOIN db.r AS r "
                        "ON l2_distance(l.embedding, r.embedding) <= 0.0;");
    REQUIRE(zero->size() == 1);
    auto left_id = zero->get<int64_t>(0, 0);
    auto right_id = zero->get<int64_t>(1, 0);
    REQUIRE_FALSE(left_id.has_error());
    REQUIRE_FALSE(right_id.has_error());
    REQUIRE(left_id.value() == 2);
    REQUIRE(right_id.value() == 12);
}

TEST_CASE("integration::l2_distance::mixed_element_types") {
    auto config = test_create_config(integration_fixture_path("test_l2_distance/mixed_element_types"));
    test_clear_directory(config);
    test_spaces space(config);
    auto* dispatcher = space.dispatcher();

    exec_ok(dispatcher, "CREATE SCHEMA db;");
    exec_ok(dispatcher, "CREATE TABLE db.t (a FLOAT[3], b DOUBLE[3]);");
    exec_ok(dispatcher, "INSERT INTO db.t (a, b) VALUES (ARRAY[0.0,0.0,0.0], ARRAY[3.0,4.0,0.0]);");

    auto cur = exec_ok(dispatcher, "SELECT l2_distance(a, b), l2_distance(b, a) FROM db.t;");
    REQUIRE(cur->size() == 1);
    REQUIRE(cur->column_count() == 2);
    for (uint64_t column = 0; column < 2; ++column) {
        REQUIRE(cur->chunks().front().data[column].type().type() == types::logical_type::DOUBLE);
        require_distance(cur, column, 0, 5.0);
    }
}
