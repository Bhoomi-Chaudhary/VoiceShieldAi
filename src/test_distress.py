from distress import predict_distress, decision

file = "../data/processed/angry/03-01-05-01-01-01-01.wav"

score, probs = predict_distress(file)

print("Distress Score:", score)
print("Probabilities:", probs)
print("Decision",decision(score))