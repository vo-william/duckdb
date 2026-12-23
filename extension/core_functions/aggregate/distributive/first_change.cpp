#include "core_functions/aggregate/distributive_functions.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/null_value.hpp"
#include "duckdb/common/value_operations/value_operations.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"

namespace duckdb {

namespace {

// generic state that works with any type
struct FirstChangeState {
	bool is_initialized;
	bool change_detected;
	Value first_value;
	Value first_time;
	Value changed_value;
	Value change_time;
};

struct FirstChangeOperation {
	template <class STATE>
	static void Initialize(STATE &state) {
		new (&state) STATE();
		state.is_initialized = false;
		state.change_detected = false;
	}

	template <class STATE>
	static void Destroy(STATE &state, AggregateInputData &aggr_input_data) {
		state.~STATE();
	}

	template <class STATE>
	static void Update(Vector inputs[], AggregateInputData &aggr_input_data, idx_t input_count, Vector &state_vector,
	                   idx_t count) {
		D_ASSERT(input_count == 2);
		auto &value_vec = inputs[0];
		auto &time_vec = inputs[1];

		UnifiedVectorFormat value_format, time_format, state_format;
		value_vec.ToUnifiedFormat(count, value_format);
		time_vec.ToUnifiedFormat(count, time_format);
		state_vector.ToUnifiedFormat(count, state_format);

		auto states = UnifiedVectorFormat::GetData<STATE *>(state_format);

		for (idx_t i = 0; i < count; i++) {
			const auto state_idx = state_format.sel->get_index(i);
			auto &state = *states[state_idx];

			const auto value_idx = value_format.sel->get_index(i);
			const auto time_idx = time_format.sel->get_index(i);

			const bool value_null = !value_format.validity.RowIsValid(value_idx);
			const bool time_null = !time_format.validity.RowIsValid(time_idx);

			if (!state.is_initialized) {
				// first value we see, so just initialize the state
				if (!value_null) {
					state.first_value = value_vec.GetValue(i);
				} else {
					state.first_value = Value();
				}
				state.first_time = time_null ? Value() : time_vec.GetValue(i);
				state.is_initialized = true;
				continue;
			}

			if (state.change_detected) {
				// we already found a change, so we can skip the rest
				continue;
			}

			// check if the value actually changed
			bool value_changed = false;
			if (value_null != state.first_value.IsNull()) {
				// null status changed, so that counts as a change
				value_changed = true;
			} else if (!value_null && !state.first_value.IsNull()) {
				// both are non-null, so compare the actual values
				Value current_value = value_vec.GetValue(i);
				if (current_value != state.first_value) {
					value_changed = true;
				}
			}

			if (value_changed) {
				state.change_detected = true;
				if (!value_null) {
					state.changed_value = value_vec.GetValue(i);
				} else {
					state.changed_value = Value();
				}
				if (!time_null) {
					state.change_time = time_vec.GetValue(i);
				} else {
					state.change_time = Value();
				}
			}
		}
	}

	template <class STATE, class OP>
	static void Combine(const STATE &source, STATE &target, AggregateInputData &aggr_input_data) {
		if (!source.is_initialized) {
			return;
		}

		if (!target.is_initialized) {
			// target isn't initialized yet, so just copy everything from source
			target = source;
			return;
		}

		// if target already found a change, keep it since it's earlier in the sorted order
		if (target.change_detected) {
			return;
		}

		// target is constant so far, so the earliest candidate is the first row of source
		if (ValueOperations::DistinctFrom(target.first_value, source.first_value)) {
			target.change_detected = true;
			target.changed_value = source.first_value;
			target.change_time = source.first_time;
			return;
		}

		// both sides start with the same value, so any change inside source is the first change
		if (source.change_detected) {
			target.change_detected = true;
			target.changed_value = source.changed_value;
			target.change_time = source.change_time;
		}
	}

	template <class STATE>
	static void Finalize(STATE &state, AggregateFinalizeData &finalize_data) {
		if (!state.is_initialized || !state.change_detected) {
			finalize_data.ReturnNull();
			return;
		}

		// create a struct with the timestamp and value
		child_list_t<Value> struct_values;
		struct_values.push_back(make_pair("timestamp", state.change_time));
		struct_values.push_back(make_pair("value", state.changed_value));

		Value struct_value = Value::STRUCT(struct_values);
		finalize_data.result.SetValue(finalize_data.result_idx, struct_value);
	}

	static bool IgnoreNull() {
		return false;
	}
};

// first_change(value, ts ORDER BY ts): the ORDER BY wrapper only forwards the explicit arguments,
// so the timestamp has to be passed as an argument as well
unique_ptr<FunctionData> FirstChangeBind(ClientContext &context, AggregateFunction &function,
                                         vector<unique_ptr<Expression>> &arguments) {
	auto value_type = arguments[0]->return_type;
	auto time_type = arguments[1]->return_type;
	function.arguments = {value_type, time_type};
	function.SetReturnType(LogicalType::STRUCT({make_pair("timestamp", time_type), make_pair("value", value_type)}));

	// use the generic implementation
	using STATE = FirstChangeState;
	using OP = FirstChangeOperation;

	function.SetStateSizeCallback(AggregateFunction::StateSize<STATE>);
	function.SetStateInitCallback(AggregateFunction::StateInitialize<STATE, OP, AggregateDestructorType::LEGACY>);
	function.SetStateUpdateCallback(OP::template Update<STATE>);
	function.SetStateCombineCallback(AggregateFunction::StateCombine<STATE, OP>);
	function.SetStateFinalizeCallback(AggregateFunction::StateVoidFinalize<STATE, OP>);
	function.SetStateDestructorCallback(AggregateFunction::StateDestroy<STATE, OP>);

	return nullptr;
}

} // namespace

AggregateFunctionSet FirstChangeFun::GetFunctions() {
	AggregateFunctionSet fun;

	// register with ANY return type - the bind function will set the proper struct return type
	// this matches the pattern used by first/last functions
	AggregateFunction generic_function({LogicalType::ANY, LogicalType::ANY}, LogicalType::ANY, nullptr, nullptr,
	                                   nullptr, nullptr, nullptr, FunctionNullHandling::DEFAULT_NULL_HANDLING, nullptr,
	                                   FirstChangeBind);
	generic_function.SetOrderDependent(AggregateOrderDependent::ORDER_DEPENDENT);
	fun.AddFunction(generic_function);

	return fun;
}

} // namespace duckdb
