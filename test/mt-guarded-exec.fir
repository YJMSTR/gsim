FIRRTL version 3.3.0
circuit MtGuardedExec :
  module MtGuardedExec :
    input clock : Clock
    input reset : UInt<1>
    input async_reset : AsyncReset
    input enable : UInt<1>
    input select : UInt<1>
    input index : UInt<2>
    input a : UInt<8>
    input b : UInt<8>
    output guarded : UInt<8>
    output opposite : UInt<8>
    output shared : UInt<8>
    output guarded_shared : UInt<8>
    output nested : UInt<8>
    output fanout0 : UInt<8>
    output fanout1 : UInt<8>
    output array_value : UInt<8>
    output state_value : UInt<8>
    output reset_state_value : UInt<8>
    output async_state_value : UInt<8>
    output memory_value : UInt<8>

    node guarded_value = bits(add(xor(a, b), UInt<8>(0h5a)), 7, 0)
    node positive_value = bits(add(a, b), 7, 0)
    node negative_value = xor(a, not(b))
    node shared_value = xor(a, b)
    node nested_value = bits(add(xor(a, not(b)), UInt<8>(0h2d)), 7, 0)
    node fanout_value = bits(add(a, not(b)), 7, 0)
    node fanout_second = xor(fanout_value, b)
    node array_index = bits(add(index, UInt<1>(1)), 1, 0)
    node reset_condition = or(enable, select)
    node async_condition = asAsyncReset(xor(asUInt(async_reset), xor(enable, select)))
    node side_value = bits(add(xor(a, b), UInt<8>(0h69)), 7, 0)
    node memory_data = xor(a, not(b))
    wire samples : UInt<8>[4]
    connect samples[0], a
    connect samples[1], b
    connect samples[2], xor(a, b)
    connect samples[3], not(a)
    regreset state : UInt<8>, clock, reset, UInt<8>(0h3c)
    regreset reset_state : UInt<8>, clock, reset_condition, UInt<8>(0h3c)
    regreset async_state : UInt<8>, clock, async_condition, UInt<8>(0h5a)
    cmem storage : UInt<8>[4]
    read mport storage_read = storage[index], clock

    connect guarded, mux(enable, guarded_value, a)
    connect opposite, mux(enable, positive_value, negative_value)
    connect shared, xor(shared_value, b)
    connect guarded_shared, mux(enable, shared_value, b)
    connect nested, mux(enable, mux(select, nested_value, a), b)
    connect fanout0, mux(enable, fanout_value, a)
    connect fanout1, mux(enable, fanout_second, b)
    connect array_value, mux(enable, samples[array_index], a)
    when enable :
      connect state, guarded_value
      printf(clock, enable, "SIDE %x\n", side_value)
      write mport storage_write = storage[index], clock
      connect storage_write, memory_data
    connect state_value, state
    connect reset_state_value, reset_state
    connect async_state_value, async_state
    connect memory_value, storage_read
