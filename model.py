import copy
import numpy as np
import json

class Model:

    #CREATION FUNCTIONS:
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

    def randomize(self, lower_weight = -1, upper_weight = 1, lower_bias = -1, upper_bias = 1):
        rng = np.random.default_rng() 
        for layer in range(len(self.weights)):
            self.weights[layer]=rng.uniform(lower_weight, upper_weight, (self.weights[layer].shape))
            self.biases[layer]=rng.uniform(lower_bias, upper_bias, (self.biases[layer].shape))


    #CALCULATION AND TESTING:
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

    @classmethod
    def loss(cls, predicted, actual): #loss function CHANGE HERE
        return float(actual-predicted)**2

    def run_tests(self, tests):
        testing_inputs = tests[0]
        testing_answers = tests[1]
        if len(testing_inputs)!=len(testing_answers):
            raise ValueError("test input and output size do not match")
        loss = 0
        for test_num in range(len(testing_inputs)):
            loss+=self.loss(self.forward_pass(testing_inputs[test_num]), testing_answers[test_num])
        return loss/float(len(testing_inputs)) #returns average loss per test
    

    
    #OTHER:
    def to_dict(self): #convert arrays to lists to be JSON friendly
        return {
            "struct" : self.struct,
            "weights" : [w.tolist() for w in self.weights],
            "biases" : [b.tolist() for b in self.biases],
            }
    
    def save(self, file_name_json):
        with open(file_name_json, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d): #convert JSON friendly lists back to arrays
        model = cls(d["struct"])
        model.weights = [np.array(w, dtype=float) for w in d["weights"]]
        model.biases  = [np.array(b, dtype=float) for b in d["biases"]]
        return model #makes a new model and returns (for reassignment)
            
    @classmethod
    def load(cls, file_name_json):
        with open(file_name_json) as f:    
            return cls.from_dict(json.load(f))
        
    def __len__(self):
        return len(self.struct)

    def __str__(self):
        return " ".join(map(str, self.struct))

    def __repr__(self):
        return json.dumps(self.to_dict())


        
