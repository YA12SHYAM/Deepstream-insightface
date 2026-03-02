import onnx

def make_output_batch_dynamic(input_path, output_path):
    print(f"Loading {input_path}...")
    model = onnx.load(input_path)

    print("Original outputs:")
    for o in model.graph.output:
        shape = [d.dim_value if d.HasField('dim_value') else d.dim_param for d in o.type.tensor_type.shape.dim]
        print(f"  {o.name}: {shape}")

        # If the first dimension is 1, change it to a dynamic parameter ('batch')
        if len(o.type.tensor_type.shape.dim) > 0:
            first_dim = o.type.tensor_type.shape.dim[0]
            if first_dim.HasField('dim_value') and first_dim.dim_value == 1:
                print(f"  -> Changing batch dim from 1 to dynamic ('batch') for output '{o.name}'")
                first_dim.ClearField('dim_value')
                first_dim.dim_param = 'batch'
    
    print(f"\nSaving modified model to {output_path}...")
    onnx.save(model, output_path)
    print("Done!")

if __name__ == '__main__':
    make_output_batch_dynamic('w600k_mbf.onnx', 'w600k_mbf_dynamic.onnx')
