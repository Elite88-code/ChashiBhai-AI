"""
Create MobileNetV3-Small TFLite model for plant disease detection
"""

import tensorflow as tf
import os

def create_mobilenetv3_model(num_classes=3, input_shape=(224, 224, 3)):
    """
    Create MobileNetV3-Small model for plant disease detection
    
    Args:
        num_classes: Number of disease classes (default: 3)
        input_shape: Input image shape
    
    Returns:
        TensorFlow model
    """
    # Load pre-trained MobileNetV3-Small (without top layers)
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet',
        pooling=None
    )
    
    # Freeze base model layers (no training for pre-trained weights)
    base_model.trainable = False
    
    # Add custom classification head
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    
    return model, base_model

def convert_to_tflite(model, output_path="models/plant_disease_model.tflite"):
    """
    Convert Keras model to TensorFlow Lite format
    
    Args:
        model: Keras model
        output_path: Path to save TFLite model
    """
    # Create models directory if not exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimizations for better performance on CPU
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float32]
    
    # Convert
    tflite_model = converter.convert()
    
    # Save the model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    # Get model size
    model_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✅ Model saved to: {output_path}")
    print(f"📦 Model size: {model_size:.2f} MB")
    
    return output_path

def main():
    print("="*50)
    print("Creating MobileNetV3-Small Model")
    print("="*50)
    
    # Create model
    print("\n📂 Creating MobileNetV3-Small model...")
    model, base_model = create_mobilenetv3_model(num_classes=3)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Print model summary
    print("\n📊 Model Summary:")
    model.summary()
    
    # Convert to TFLite
    print("\n🔄 Converting to TensorFlow Lite...")
    tflite_path = convert_to_tflite(model)
    
    # Test the model
    print("\n🧪 Testing model with dummy input...")
    import numpy as np
    dummy_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
    
    # Test Keras model
    keras_output = model.predict(dummy_input)
    print(f"Keras model output shape: {keras_output.shape}")
    
    # Test TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    interpreter.set_tensor(input_details[0]['index'], dummy_input)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(output_details[0]['index'])
    print(f"TFLite model output shape: {tflite_output.shape}")
    
    print("\n✅ Model creation complete!")
    print(f"📍 Model location: {tflite_path}")

if __name__ == "__main__":
    main()