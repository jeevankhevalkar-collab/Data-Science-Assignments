# Section D — AI-Augmented Learning Submission

## 1. Exact prompt given to the AI tool
"Build a Keras Sequential neural network to classify food delivery orders into three priority levels (Low, Medium, High) using at least three numeric input features. Train the model for 20 epochs and print training accuracy after every epoch. Plot training and validation loss curves side by side using Matplotlib. Save the final trained model as food_priority_model.keras, reload it, and make and print one test prediction."

## 2. AI's original code
The initial AI solution is represented by `section_D_ai_original.py`.

## 3. Corrected version
The corrected solution is `section_D_corrected.py`. It uses one-hot encoded labels, Softmax for mutually exclusive classes, categorical cross-entropy, a validation split, and saves/reloads the Keras model.

## 4. Correction note (3–4 lines)
I checked the output layer and changed it to Softmax because the task has three mutually exclusive classes.  
I one-hot encoded the target labels and used categorical cross-entropy for multi-class classification.  
I included a validation split and plotted both training and validation loss to monitor generalization.  
I also reloaded the saved model and tested it with a sample input to verify inference.
