from model import Model

model1 = Model([2,3,3,1])
print(model1.forward_pass([3,2]))

inputs = [[4,5],[7,12],[5,12],[0,5],[3,2],[7,6]]
answers = [-1,-5,-7,-5,1,1]

print(model1.run_tests(inputs,answers))
