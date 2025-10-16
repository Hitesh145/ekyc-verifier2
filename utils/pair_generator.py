import os
import random

def is_valid_image(path):
    return os.path.isfile(path) and path.lower().endswith(('.jpg', '.jpeg', '.png'))

def generate_siamese_pairs(root_dir, num_pairs=100, seed=None):
    if seed is not None:
        random.seed(seed)

    pairs = []
    persons = [p for p in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, p))]

    for _ in range(num_pairs):
        # Positive pair
        person = random.choice(persons)
        person_dir = os.path.join(root_dir, person)
        imgs = [img for img in os.listdir(person_dir) if is_valid_image(os.path.join(person_dir, img))]
        if len(imgs) >= 2:
            img1, img2 = random.sample(imgs, 2)
            img1_path = os.path.join(person_dir, img1)
            img2_path = os.path.join(person_dir, img2)
            pairs.append((img1_path, img2_path, 1))

        # Negative pair
        p1, p2 = random.sample(persons, 2)
        img1_dir = os.path.join(root_dir, p1)
        img2_dir = os.path.join(root_dir, p2)
        img1_list = [img for img in os.listdir(img1_dir) if is_valid_image(os.path.join(img1_dir, img))]
        img2_list = [img for img in os.listdir(img2_dir) if is_valid_image(os.path.join(img2_dir, img))]
        if img1_list and img2_list:
            img1 = random.choice(img1_list)
            img2 = random.choice(img2_list)
            img1_path = os.path.join(img1_dir, img1)
            img2_path = os.path.join(img2_dir, img2)
            pairs.append((img1_path, img2_path, 0))

    return pairs