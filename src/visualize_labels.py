import cv2

image_path = "data/kitti/image_2/image_2/000006.png"
image = cv2.imread(image_path)

with open("data/kitti/label_2/label_2/000006.txt", "r") as f:
    lines = f.readlines()


def find_coordinates_xandy(lines):
    car_box = []
    for line in lines:

        parts = line.split()
        object = parts[0]

        if object != "Car":
            continue

        x1 = float(parts[4])
        y1 = float(parts[5])
        x2 = float(parts[6])
        y2 = float(parts[7])
        z = float(parts[13])

        car_box.append((x1, y1, x2, y2, z))
    return car_box

if __name__ == "__main__":

    car_box = find_coordinates_xandy(lines)

    for x1, y1, x2, y2, z in car_box:
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        print("Ground truth depth:", z)

    cv2.imshow("KITTI Bounding Box", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
