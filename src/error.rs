type Source = Box<dyn std::error::Error + Send + Sync>;

/// Why a text could not be aligned.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The audio file cannot be opened or read.
    #[error("cannot read the audio file")]
    Io(#[from] std::io::Error),
    /// The audio is damaged or of an unknown format.
    #[error("cannot decode the audio")]
    Decode(#[source] Source),
    /// The file has no audio track that can be decoded.
    #[error("the file has no audio that can be decoded")]
    NoAudio,
    /// The sample rate of the audio cannot be changed to 16 kHz.
    #[error("cannot resample the audio")]
    Resample(#[source] Source),
    /// ONNX Runtime or Core ML could not load or run the model.
    #[error("the model failed")]
    Model(#[source] Source),
    /// This build of the crate cannot run such a model: Core ML models (`.mlmodelc`) need an Apple system and the
    /// feature `core-ml`, all others the feature `onnx`.
    #[error("this build cannot run a model of this format")]
    Unsupported,
    /// It is not the model this crate knows.
    #[error("the model does not give the probabilities of {expected} symbols")]
    WrongModel {
        /// How many symbols a frame the model should tell apart.
        expected: usize,
    },
    /// The model gave infinity or something that is not a number.
    #[error("the model gave something that is not a number")]
    NotNumbers,
    /// An option has a value that makes no sense.
    #[error("the option `{0}` is out of range")]
    InvalidOption(&'static str),
    /// The bytes are not those of [`Emissions::bytes`](crate::Emissions::bytes), or of another version of this crate.
    #[error("the saved emissions are damaged or of another version")]
    InvalidEmissions,
    /// The text has no words the model can read.
    #[error("the text has no words the model can read")]
    NoWords,
    /// The recording is empty, or too short for the text.
    #[error("the recording is too short for the text")]
    TooShort,
    /// Too few words of the text were heard to align a recording this long.
    #[error("too few words of the text were heard in the recording to align one this long")]
    NotMatched,
}

/// These hide the types of other crates: a new version of one does not change the interface of this crate.
impl Error {
    pub(crate) fn decode(error: symphonia::core::errors::Error) -> Self {
        Self::Decode(Box::new(error))
    }

    pub(crate) fn resample(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Resample(Box::new(error))
    }

    #[cfg(feature = "onnx")]
    pub(crate) fn model(error: impl Into<ort::Error>) -> Self {
        Self::Model(Box::new(error.into()))
    }

    #[cfg(all(target_vendor = "apple", feature = "core-ml"))]
    pub(crate) fn core_ml(message: impl Into<String>) -> Self {
        Self::Model(message.into().into())
    }
}
