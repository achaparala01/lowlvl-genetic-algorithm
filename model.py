import numpy as np

class Model:

    #creation functions:
    def __init__(self, struct): #np representation of structure e.g. [2,4,7,2]
        self.struct = struct
        self.weights = [] #weights and biases start from self.struct[1]
        self.biases = []

        prev_layer_size = self.struct[0]
        for layer_size in self.struct[1:]:
            if layer_size<1:
                raise ValueError("all layers must have atleast 1 node")
            self.biases.append(np.zeros(layer_size))
            self.weights.append(np.full((layer_size, prev_layer_size),1))
            prev_layer_size = layer_size
             
    def manual_overwrite(self, struct, weights, biases):
        self.struct = struct
        self.weights = weights
        self.biases = biases


    #calculation and training:
    def forward_pass(self, input):
        if len(input)!=self.struct[0]:
            raise ValueError("Input array size does not match input layer")

        #input = input #this is the base case
        for layer in range(len(self.struct)-1):
            weights = self.weights[layer]
            biases = self.biases[layer]
            #out = in*w + b
            input = biases+(weights@input)
            #activation function ADD HERE:

        return input
                

    
    #other:
    def save(self):
        pass

    def load(self, file_name_json):
        pass

    def __len__(self):
        return len(self.struct)
