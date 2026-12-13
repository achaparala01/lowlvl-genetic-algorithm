from model import Model
import copy
import numpy as np

class Genetics:
    def __init__(self):
        pass




    #static functions
    @classmethod
    def validate(cls, model, validation_tests):
        return model.run_tests(validation_tests)
    
    @classmethod
    def flat_optimization(cls, input_model, tests, trials=100):
        model = copy.deepcopy(input_model)
        minimum_loss = model.run_tests(tests)
        saved_model = copy.deepcopy(model)
        for i in range(trials):
            model.randomize()
            loss = model.run_tests(tests)
            if loss<minimum_loss:
                saved_model = copy.deepcopy(model)
                minimum_loss = loss
        return saved_model
        
