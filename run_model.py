from model import Model

model1 = Model([2,3,3,1])
print(model1.forward_pass([3,2]))

print( Model.loss(model1.forward_pass([3, 2]), 1))
