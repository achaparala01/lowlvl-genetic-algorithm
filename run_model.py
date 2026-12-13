from model import Model

model1 = Model([2,3,3,2])
print(model1.forward_pass([2,3]))
print(repr(model1))
print(model1)

model1.save("model.json")
model2 = Model.load("model.json")
print(model2)
