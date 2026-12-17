rule "radonMemoryCore_update_worldview_requires_the_divisor_must_not_be_zero"
  tier: pure
  effect: pure
  given:
  when: call precondition "The divisor must not be zero."
  then:
    throw "The divisor must not be zero."
  contracts:
    pre: call requires "The divisor must not be zero."
  examples: