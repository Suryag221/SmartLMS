const express = require("express");
const User = require('../models/User');
const Course = require('../models/Course'); // Assuming you have a Course model
const { verifyToken } = require('../middleware/verifyToken');
const router = express.Router();

// In your courseRoutes.js or relevant routes file
router.post("/create", verifyToken, async (req, res) => {
  const { name, description, duration } = req.body;
  
  if (!name || !description || !duration) {
    return res.status(400).json({ error: "All fields are required" });
  }

  try {
    const newCourse = new Course({
      name,
      description,
      duration,
      instructor: req.user.username, // Using username of the logged-in instructor
    });

    await newCourse.save();
    res.status(200).json({ message: "Course created successfully" });
  } catch (err) {
    console.error("Error creating course:", err.message);
    res.status(500).json({ error: "Error creating course" });
  }
});

module.exports = router;