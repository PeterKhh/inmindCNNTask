# Step 1:

### +1.12% test accuracy (63.56%)

batch=128, epochs=50, CIFAR aug + proper norm, cosine LR, weight decay and more...

# Step 2:

### +3.02% test accuracy (66.58%)

Changed model to ResNet18

# Step 2b:

### +21.12% test accuracy (87.70%)

Fixed a bug in splits, used clipping

# Step 3:

### +4.74% test accuracy (92.44%)

Better training recipe

# Step 4:

### +2.01% test accuracy (94.45%)

Random Augments 

# Step 5:

### +1.03% test accuracy (95.48%)

Mixup Regularization