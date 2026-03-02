import onnx
import sys

def make_batch_dynamic(model_path, out_path):
    print(f"Modifying {model_path} to have dynamic batch dimension...")
    model = onnx.load(model_path)
    
    # Change input batch dimension
    for input_tensor in model.graph.input:
        input_tensor.type.tensor_type.shape.dim[0].dim_param = 'batch_size'
        
    # Change output batch dimensions
    # Note: For some models, the first dimension might not be batch, 
    # but for SCRFD explicit-shape, it should be.
    for output_tensor in model.graph.output:
        # Check if it has dimensions
        if len(output_tensor.type.tensor_type.shape.dim) > 0:
            output_tensor.type.tensor_type.shape.dim[0].dim_param = 'batch_size'

    onnx.save(model, out_path)
    print(f"Saved modified model to {out_path}")

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python modify_scrfd_dynamic.py <input.onnx> <output.onnx>")
    else:
        make_batch_dynamic(sys.argv[1], sys.argv[2])
