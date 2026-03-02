import onnx

def inspect_onnx(model_path):
    print(f"Loading model: {model_path}...\n")
    model = onnx.load(model_path)
    
    print("--- INPUTS ---")
    for i in model.graph.input:
        print(f"Name: '{i.name}' | Shape: {[d.dim_value for d in i.type.tensor_type.shape.dim]}")

    print("\n--- OUTPUTS ---")
    for o in model.graph.output:
        # These names must exactly match your C++ parser and config file
        print(f"Name: '{o.name}' | Shape: {[d.dim_value for d in o.type.tensor_type.shape.dim]}")

if __name__ == '__main__':
    inspect_onnx('det_500m.onnx')
