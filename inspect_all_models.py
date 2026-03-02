import onnx

def inspect(path):
    print(f'=== {path} ===')
    try:
        model = onnx.load(path)
        print('Inputs:')
        for i in model.graph.input:
            shape = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in i.type.tensor_type.shape.dim]
            print(f'  {i.name}: {shape}')
        print('Outputs:')
        for o in model.graph.output:
            shape = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in o.type.tensor_type.shape.dim]
            print(f'  {o.name}: {shape}')
    except Exception as e:
        print(f"Error loading {path}: {e}")
    print()

if __name__ == "__main__":
    inspect('det_500m.onnx')
    inspect('det_500m_explicit.onnx')
    inspect('w600k_mbf.onnx')
    
