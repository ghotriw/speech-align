//! Runs a compiled Core ML model.

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;

use block2::StackBlock;
use objc2::AllocAnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel, MLModelConfiguration,
    MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSNumber, NSString, NSURL};

use crate::{CoreMlUnits, Error};

/// The input of `tools/export_coreml.py`.
const SAMPLES: usize = 112_000;

pub(crate) struct CoreMl {
    model: Retained<MLModel>,
    input: Retained<MLMultiArray>,
}

// SAFETY: a prediction may run on any thread, and `run` takes the model for itself.
unsafe impl Send for CoreMl {}

fn failure(error: Retained<NSError>) -> Error {
    Error::core_ml(error.localizedDescription().to_string())
}

impl CoreMl {
    pub fn load(path: &Path, units: CoreMlUnits) -> Result<Self, Error> {
        let path = path.to_str().ok_or_else(|| Error::core_ml("the path is not UTF-8"))?;
        let url = NSURL::fileURLWithPath(&NSString::from_str(path));
        let units = match units {
            CoreMlUnits::NeuralEngine => MLComputeUnits::CPUAndNeuralEngine,
            CoreMlUnits::Gpu => MLComputeUnits::CPUAndGPU,
            CoreMlUnits::All => MLComputeUnits::All,
        };
        let shape = NSArray::from_retained_slice(&[NSNumber::new_usize(1), NSNumber::new_usize(SAMPLES)]);
        // SAFETY: the objects are made here and used as Core ML documents.
        unsafe {
            let configuration = MLModelConfiguration::new();
            configuration.setComputeUnits(units);
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &configuration).map_err(failure)?;
            let input = MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &shape,
                MLMultiArrayDataType::Float32,
            )
            .map_err(failure)?;
            Ok(Self { model, input })
        }
    }

    pub fn samples(&self) -> usize {
        SAMPLES
    }

    /// The scores of every frame, `expected` each, for `samples()` samples.
    pub fn run(&mut self, sound: &[f32], expected: usize) -> Result<Vec<f32>, Error> {
        assert_eq!(sound.len(), SAMPLES);
        autoreleasepool(|_| {
            write(&self.input, sound)?;
            // SAFETY: these calls have no conditions beyond the types of their arguments.
            let scores = unsafe {
                let value = MLFeatureValue::featureValueWithMultiArray(&self.input);
                let value: &AnyObject = &value;
                let values = NSDictionary::from_slices(&[&*NSString::from_str("x")], &[value]);
                let provider = MLDictionaryFeatureProvider::alloc();
                let input =
                    MLDictionaryFeatureProvider::initWithDictionary_error(provider, &values).map_err(failure)?;
                let output = self.model.predictionFromFeatures_error(ProtocolObject::from_ref(&*input));
                output.map_err(failure)?.featureValueForName(&NSString::from_str("y"))
            };
            // SAFETY: as above.
            let scores = scores.and_then(|value| unsafe { value.multiArrayValue() });
            let scores = scores.ok_or_else(|| Error::core_ml("the model has no output y"))?;
            read(&scores, expected)
        })
    }
}

/// Puts the samples into an array of one row.
fn write(array: &MLMultiArray, sound: &[f32]) -> Result<(), Error> {
    let done = Cell::new(false);
    let handler = StackBlock::new(|bytes: NonNull<c_void>, size: isize, strides: NonNull<NSArray<NSNumber>>| {
        // SAFETY: Core ML keeps the strides while this runs.
        let stride = unsafe { strides.as_ref() }.lastObject().map_or(1, |stride| stride.as_usize());
        if ((sound.len() - 1) * stride + 1) * size_of::<f32>() > size as usize {
            return;
        }
        let bytes = bytes.cast::<f32>().as_ptr();
        for (index, sample) in sound.iter().enumerate() {
            // SAFETY: the array is Float32, belongs to us, and the last sample is inside `size`.
            unsafe { *bytes.add(index * stride) = *sample };
        }
        done.set(true);
    });
    // SAFETY: the handler keeps to the size it is given.
    unsafe { array.getMutableBytesWithHandler(&handler) };
    if done.get() { Ok(()) } else { Err(Error::core_ml("the input is smaller than the sound")) }
}

/// The values of an array of 1 x frames x `expected`, frame by frame.
fn read(array: &MLMultiArray, expected: usize) -> Result<Vec<f32>, Error> {
    let sizes = |array: Retained<NSArray<NSNumber>>| -> Vec<usize> { array.iter().map(|n| n.as_usize()).collect() };
    // SAFETY: these only read properties.
    let (shape, strides, kind) = unsafe { (sizes(array.shape()), sizes(array.strides()), array.dataType()) };
    let (&[1, frames, symbols], &[_, frame, symbol]) = (shape.as_slice(), strides.as_slice()) else {
        return Err(Error::core_ml(format!("the output has the shape {shape:?}")));
    };
    if symbols != expected || frames == 0 {
        return Err(Error::WrongModel { expected });
    }
    if kind != MLMultiArrayDataType::Float32 {
        return Err(Error::core_ml("the output is not Float32"));
    }
    let values = RefCell::new(Vec::with_capacity(frames * symbols));
    let handler = StackBlock::new(|bytes: NonNull<c_void>, size: isize| {
        if ((frames - 1) * frame + (symbols - 1) * symbol + 1) * size_of::<f32>() > size as usize {
            return;
        }
        let bytes = bytes.cast::<f32>().as_ptr();
        // SAFETY: the array is Float32, and the last value is inside `size`.
        let value = |index: usize| unsafe { *bytes.add(index / symbols * frame + index % symbols * symbol) };
        values.borrow_mut().extend((0..frames * symbols).map(value));
    });
    // SAFETY: the handler keeps to the size it is given.
    unsafe { array.getBytesWithHandler(&handler) };
    let values = values.into_inner();
    if values.is_empty() { Err(Error::core_ml("the output is smaller than its shape")) } else { Ok(values) }
}
