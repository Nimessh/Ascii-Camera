import cv2

print("Starting Camera Search...")

# We will test the first 5 indexes
for index in range(5):
    print(f"\nTesting Index {index}...")

    # Try the default Windows backend first
    cap = cv2.VideoCapture(index)

    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ SUCCESS! Working camera found at index {index}")
            print("Showing camera feed for 3 seconds...")
            cv2.imshow(f"Test Index {index}", frame)
            cv2.waitKey(3000)
            cv2.destroyAllWindows()
            cap.release()
            break  # Stop searching once we find it
        else:
            print(f"⚠️ Index {index} connected, but returned a blank frame.")
            cap.release()
    else:
        print(f"❌ Nothing found at index {index}.")
