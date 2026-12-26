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

use crate::features::{BANDS, STEP};
use crate::{CoreMlUnits, Error, Kind};

/// A model with an input of a fixed size: 1 x samples for wav2vec2, 1 x bands x columns of a spectrum for the Conformer.
pub(crate) struct CoreMl {
    model: Retained<MLModel>,
    input: Retained<MLMultiArray>,
    kind: Kind,
    /// Values in a row of the input: samples or columns.
    columns: usize,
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
        // SAFETY: the objects are made here and used as Core ML documents.
        unsafe {
            let configuration = MLModelConfiguration::new();
            configuration.setComputeUnits(units);
            let model = MLModel::modelWithContentsOfURL_configuration_error(&url, &configuration).map_err(failure)?;
            let description = model.modelDescription().inputDescriptionsByName().objectForKey(&NSString::from_str("x"));
            let shape = description
                .and_then(|input| input.multiArrayConstraint())
                .ok_or_else(|| Error::core_ml("the model has no input x"))?
                .shape();
            let (kind, columns) = match *sizes(&shape) {
                [1, samples] if samples > 1 => (Kind::Wav2Vec2, samples),
                [1, BANDS, columns] if columns > 1 => (Kind::Conformer, columns),
                ref other => return Err(Error::core_ml(format!("the input has the shape {other:?}"))),
            };
            let input = MLMultiArray::initWithShape_dataType_error(
                MLMultiArray::alloc(),
                &shape,
                MLMultiArrayDataType::Float32,
            )
            .map_err(failure)?;
            Ok(Self { model, input, kind, columns })
        }
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Samples the input has room for.
    pub fn samples(&self) -> usize {
        if self.kind == Kind::Conformer { self.columns * STEP } else { self.columns }
    }

    /// The scores of every frame, `expected` each. Rows shorter than those of the model are filled up with zeros.
    pub fn run(&mut self, rows: &[f32], columns: usize, expected: usize) -> Result<Vec<f32>, Error> {
        assert!((1..=self.columns).contains(&columns), "{columns} of {}", self.columns);
        autoreleasepool(|_| {
            write(&self.input, rows, columns, self.columns)?;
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

fn sizes(array: &NSArray<NSNumber>) -> Vec<usize> {
    array.iter().map(|number| number.as_usize()).collect()
}

/// Puts rows of `columns` values into an array whose rows have room for `room`, and zeros after them.
fn write(array: &MLMultiArray, rows: &[f32], columns: usize, room: usize) -> Result<(), Error> {
    let done = Cell::new(false);
    let handler = StackBlock::new(|bytes: NonNull<c_void>, size: isize, strides: NonNull<NSArray<NSNumber>>| {
        // SAFETY: Core ML keeps the strides while this runs.
        let strides = sizes(unsafe { strides.as_ref() });
        let [.., next_row, next] = *strides else { return };
        let last = (rows.len() / columns - 1) * next_row + (room - 1) * next;
        if (last + 1) * size_of::<f32>() > size as usize {
            return;
        }
        let bytes = bytes.cast::<f32>().as_ptr();
        for (index, row) in rows.chunks(columns).enumerate() {
            for (column, value) in row.iter().copied().chain(std::iter::repeat(0.0)).take(room).enumerate() {
                // SAFETY: the array is Float32, belongs to us, and the last value is inside `size`.
                unsafe { *bytes.add(index * next_row + column * next) = value };
            }
        }
        done.set(true);
    });
    // SAFETY: the handler keeps to the size it is given.
    unsafe { array.getMutableBytesWithHandler(&handler) };
    if done.get() { Ok(()) } else { Err(Error::core_ml("the input is smaller than its shape")) }
}

/// The values of an array of 1 x frames x `expected`, frame by frame.
fn read(array: &MLMultiArray, expected: usize) -> Result<Vec<f32>, Error> {
    // SAFETY: these only read properties.
    let (shape, strides, kind) = unsafe { (sizes(&array.shape()), sizes(&array.strides()), array.dataType()) };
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
