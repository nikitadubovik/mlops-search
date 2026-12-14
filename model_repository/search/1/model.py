import faiss
import triton_python_backend_utils as pb_utils


class TritonPythonModel:

    def initialize(self, args):
        self.index = faiss.read_index("/data/index.faiss")

    def execute(self, requests):
        responses = []

        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(
                request, "EMBEDDING"
            ).as_numpy()

            _, ids = self.index.search(vector.reshape(1, -1), 5)

            output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0])

            responses.append(
                pb_utils.InferenceResponse(output_tensors=[output])
            )

        return responses