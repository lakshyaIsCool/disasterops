import assert from "node:assert/strict";
import { test } from "node:test";
import { amount, citations, clock, count, day, span, words } from "./format.ts";

test("counts match the rounding used in report text", () => {
  assert.deepEqual([0, 999, 1234, 35_649, 1_234_567].map(count), ["0", "999", "1,230", "35,600", "1,230,000"]);
});

test("small areas keep one decimal", () => {
  assert.deepEqual([amount(17.83, "km2"), amount(102.4, "km2"), amount(12.6, "people")], ["17.8", "102", "13"]);
});

test("the best value stays inside the range and the bar stays visible", () => {
  const s = span({ lower: 200, value: 6000, upper: 36_000 }, 36_000);
  assert.ok(s.left < s.at && s.at < s.left + s.width);
  assert.ok(Math.abs(s.left + s.width - 100) < 0.01);
  assert.ok(span({ lower: 0, value: 0, upper: 0 }, 0).width > 0);
});

test("citations are separated from sentences", () => {
  assert.deepEqual(citations("Water is high [C1]. People moved [C2, C3]."), [
    { text: "Water is high", ids: ["C1"] },
    { text: ". People moved", ids: ["C2", "C3"] },
    { text: ".", ids: [] },
  ]);
});

test("dates are in UTC and keys read as words", () => {
  assert.equal(day("2017-06-02T23:30:00+00:00"), "2 Jun 2017");
  assert.equal(clock("2017-06-02T23:30:05+00:00"), "23:30:05");
  assert.equal(words("1. Leeds Int. School, km"), "1. Leeds Int. School, km");
  assert.equal(words("tool.called"), "Tool: called");
});
