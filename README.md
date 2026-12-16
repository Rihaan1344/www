# How to Train a Neural Network

The goal of this project is to create a visualisation of a neural network, 
except it's like a game. An ESP32(running
micropython) and several other peripherals are used to make it interactive
rather than just another video game on the screen.

The first attempt failed, due to hardware inconsistencies in the wiring(female jumper
wires often faced loose connections with male headers, leading to
noisy data transfer). The second attempt(in progress),
attempts to fix this mistake with the help of PCB's for each neuron,
and only soldering with ~22-24 AWG wire, to minimize noise.

## Components and Structure:
- The physical model is a huge carboard sheet(~46 x 15 in)
- It has circular wholes of 3.5in radius cut into it, on which
plates of 4.5in radius would be places, representing neurons.
- There's the first input neuron, then two hidden layers, each 
consisting of two neurons, and then the output neuron.
- The small size of the network is due to physical constrictions
on the size of the project, and the computational restrictions 
of an ordinary ESP32(the chosen microcontroller).
- A WS2812b LED strip connects the neurons.
- An LCD on the output neuron states the stage of the game(calculating
gradients, or waiting for backprop).
- Each neuron itself(represented by the plates earlier) have different
peripherals depending on their position.
- The very first input neuron has no peripherals.
- The four neurons in the hidden layers follow the same pattern:
a pair of dot matrix displays on the top, a pair on the bottom,
a potentiometer to the left, and an LED to the right.
- The top pair show the output of that neuron during the forward pass,
and the gradient by which the weights and biases of that neuron
need to be updated in the backward pass(more on this later).
- The bottom pair show the value of the weights and biases.
- Since there are multiple parameters for each neuron, the bottom pair cannot only
show one weight or only the bias.
- Instead, for each neuron, in the code, post-activation, the output
of that neuron is multiplied by a "pseudo" parameter _p_. The 
reason I've termed it a "pseudo parameter" is because it does not 
affect the non-linearity or overall structure of the network at all, 
but it does give us a single value to show as a neuron's "weight"
- Between hidden layers, there are buttons, which represented
activation functions(ReLU).

## Workflow:
1. Game begins, and a moving light on the LED strip shows signal propogation.
2. Once the light reaches the first hidden layer, the output of each of those neurons
is shown, and so are their pseudo-parameters.
3. The game pauses for a random amount of time(2-7 seconds),
before the light resumes sprinting to the next layer.
4. Before the next layer is reached, the player must hit the activation
function button, else the game ends.
5. Steps 3 and 4 repeat for hidden layer 2 and output neuron.
6. In the backward pass, gradients are calculated and displayed for each neuron.
7. Potentiometers are used to adjust pseudo-parameter values until gradient descent is 
completed. 
8. This must be done in 15 seconds, else the game ends.
8. Repeat.

## Dataset, Citations and Credits:

The CCPP(Combined Cycle Power Plant) dataset has been used, 
having four features - temperature, pressure, relative humidity, and exhaust vacuum,
with the target bein the electricity produced by the power plant in megawatts.

It has been cited [here](citation.md)
## Tech Stack  
**Client:** TypeScript, React, Next.js  

**Server:** Node, Express, GraphQL  

## Badges  
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)  
[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://choosealicense.com/licenses/gpl-3.0/)  
[![AGPL License](https://img.shields.io/badge/license-AGPL-blue.svg)](https://choosealicense.com/licenses/gpl-3.0/)  

## Run Locally  
Clone the project  

~~~bash  
  git clone https://link-to-project
~~~

Go to the project directory  

~~~bash  
  cd my-project
~~~

Install dependencies  

~~~bash  
npm install
~~~

Start the server  

~~~bash  
npm run start
~~~  

## License  
[MIT](https://choosealicense.com/licenses/mit/)  

## Demo  
Insert gif or link to demo  
