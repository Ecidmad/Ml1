def neuralNetwork(inp, weights):

    prediction = [0,0]

    for i in range(len(weights)):

        prediction[i] = inp * weights[i]

    return prediction
t = 2
w = [0.2, 0.5]
wb = w
s = 0.1
ch1 = 0
ch2 = 0
while not (ch1 and ch2):
    outputs = neuralNetwork(t,w)
    print ("\n", w," * ", t, " = ", neuralNetwork(t,w))
    if outputs[0] < 5: w[0] += s
    elif outputs[0] >= 5: 
        print("\n", w, t) 
        ch1 = 1
    if outputs[1] < 5: w[1] += s
    elif outputs[1] >= 5: 
        print("\n", w, t) 
        ch2 = 1
