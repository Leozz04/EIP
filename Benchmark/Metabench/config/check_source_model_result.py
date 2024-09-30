import json


def check_source_model(list_roots):
    compare_model = []
    for file in list_roots:
        with open(f"/Users/Leo/Documents/GitHub/Benchmarks/repo/stat/ML iteration/Model_performance_{file}.json") as f:
            data = json.load(f)
            Model_names = data["Model_name"]
            Model_names = sorted(Model_names)
            compare_model.append(Model_names)
    for i in range(len(compare_model)):
        for j in range(i + 1, len(compare_model)):
            if compare_model[i] != compare_model[j]:
                print("Model list is not the same")
                for model in compare_model[i]:
                    if model not in compare_model[j]:
                        print(f"Model {model} is not in the {list_roots[1]}")
                for model in compare_model[j]:
                    if model not in compare_model[i]:
                        print(f"Model {model} is not in the {list_roots[0]}")
    print("Model list is the same")
    return None


check_source_model(["MMLU_Pro", "BBH"])