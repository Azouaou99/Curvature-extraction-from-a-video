2. ## Process the experimental videos
  
   a. Split the video into frames and extract them: `Frames_read.py`
   b. Identify the first point on the curve: `startpoint.py`, (can be done manually, just find the coordinates of the first point).
   c. Extract the curve from the images: `Track_curve.py` ( 1 image), `Track_curve_all_images.py` ( all images of a folder).
   d. Extract the curve from the images + approximate it with a constant curvature curve and evaluate the curvature: `Curve_fitting.py` ( 1 image), `Curve_fitting_all_images.py` ( all images of a folder).
   
