"""The actions of the deployed models."""

# The Categories model is told which action to make by a 1 in the place of that action.
# Walk is the last place: the deployed model was trained in this order.
CATEGORY_VECTORS = {
    "Walk":             [0.0, 0.0, 0.0, 1.0],
    "Jump":             [0.0, 0.0, 1.0, 0.0],
    "Turn":             [0.0, 1.0, 0.0, 0.0],
    "LookOverShoulder": [1.0, 0.0, 0.0, 0.0],
}
ACTIONS = list(CATEGORY_VECTORS)
