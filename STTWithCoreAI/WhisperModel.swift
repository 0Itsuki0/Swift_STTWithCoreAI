//
//  WhisperModel.swift
//  STTWithCoreAI
//
//  Created by Itsuki on 2026/07/14.
//

import AVFAudio
import Accelerate
import CoreAI
import Foundation

final class WhisperModel {
    enum WhisperError: Error {
        case resampleFailed
        case functionNotFound
        case invalidFunction(String)
        case unknownLanguage(String)
        case missingToken(String)
    }

    // whisper-large-v3-turbo constants
    private static let sampleRate = 16_000
    private static let chunkSamples = 480_000  // 30 s
    private static let nFFT = 400
    private static let numFreqBins = 201  // nFFT / 2 + 1
    private static let hopLength = 160
    private static let numMelBins = 128
    private static let numFrames = 3000
    private static let maxTargetPositions = 448

    private let function: InferenceFunction

    // Tokenizer state (vocab.json / added_tokens.json)
    private let idToToken: [Int: String]
    private let addedTokens: [String: Int]
    private let byteDecoder: [Character: UInt8]
    private let endOfTextId: Int

    // Precomputed DSP tables
    private let hannWindow: [Float]
    private let cosTable: [Float]  // nFFT x numFreqBins
    private let sinTable: [Float]
    private let melFilters: [Float]  // numFreqBins x numMelBins

    init(modelURL: URL, vocabURL: URL, addedTokenURL: URL) async throws {
        let model = try await AIModel(contentsOf: modelURL)
        guard let function = try model.loadFunction(named: "main")
        else {
            throw WhisperError.functionNotFound
        }
        // Check signatures
        let functionDescriptor = function.descriptor

        guard
            let valueDescriptor = functionDescriptor.inputDescriptor(
                of: "input_features"
            ),
            case .ndArray(let arrayDescriptor) = valueDescriptor,
            arrayDescriptor.shape == [1, Self.numMelBins, Self.numFrames],
            arrayDescriptor.scalarType == .float32
        else {
            // Handle input not found, or an unexpected type.
            throw WhisperError.invalidFunction(
                "input_features input is not found or has an unexpected type."
            )
        }

        // not checking shape here as the len is variable
        guard
            let valueDescriptor = functionDescriptor.inputDescriptor(
                of: "decoder_input_ids"
            ),
            case .ndArray(let arrayDescriptor) = valueDescriptor,
            arrayDescriptor.scalarType == .int32
        else {
            // Handle input not found, or an unexpected type.
            throw WhisperError.invalidFunction(
                "decoder_input_ids input is not found or has an unexpected type."
            )
        }

        guard
            let valueDescriptor = functionDescriptor.outputDescriptor(
                of: "logits"
            ),
            case .ndArray(let arrayDescriptor) = valueDescriptor,
            arrayDescriptor.scalarType == .float32
        else {
            // Handle input not found, or an unexpected type.
            throw WhisperError.invalidFunction(
                "logits output is not found or has an unexpected type."
            )
        }

        self.function = function

        let vocabData = try Data(
            contentsOf: vocabURL
        )
        let vocab = try JSONDecoder().decode(
            [String: Int].self,
            from: vocabData
        )
        var idToToken: [Int: String] = [:]
        idToToken.reserveCapacity(vocab.count)
        for (token, id) in vocab { idToToken[id] = token }
        self.idToToken = idToToken

        let addedData = try Data(
            contentsOf: addedTokenURL
        )
        self.addedTokens = try JSONDecoder().decode(
            [String: Int].self,
            from: addedData
        )
        guard let eot = addedTokens["<|endoftext|>"] ?? vocab["<|endoftext|>"]
        else {
            throw WhisperError.missingToken("<|endoftext|>")
        }
        self.endOfTextId = eot

        self.byteDecoder = Self.makeByteDecoder()
        self.hannWindow = (0..<Self.nFFT).map {
            0.5 * (1 - cos(2 * Float.pi * Float($0) / Float(Self.nFFT)))
        }
        (self.cosTable, self.sinTable) = Self.makeDFTTables()
        self.melFilters = Self.makeMelFilters()
    }

    // MARK: - Generation
    func generate(audio: URL, language: String = "en") async throws -> String {
        let (_, audio) = try AudioUtils.loadAudioArray(
            from: audio,
            sampleRate: Self.sampleRate
        )
        return try await self.generate(audio: audio, language: language)
    }

    /// audio: 16 kHz mono samples. Returns the transcribed text.
    func generate(audio: [Float], language: String = "en") async throws
        -> String
    {
        var pieces: [String] = []
        var start = 0
        while start < audio.count {
            let end = min(start + Self.chunkSamples, audio.count)
            let text = try await transcribeChunk(
                Array(audio[start..<end]),
                language: language
            )
            .trimmingCharacters(in: .whitespacesAndNewlines)
            if !text.isEmpty { pieces.append(text) }
            start = end
        }
        return pieces.joined(separator: " ")
    }

    private func transcribeChunk(_ audio: [Float], language: String)
        async throws -> String
    {
        var features = NDArray(
            shape: [1, Self.numMelBins, Self.numFrames],
            scalarType: .float32
        )
        var featureView = features.mutableView(as: Float.self)
        featureView.copyElements(from: logMelSpectrogram(audio))

        var tokens = try promptTokens(language: language)
        let promptCount = tokens.count

        while tokens.count < Self.maxTargetPositions {
            // Always run with one fixed decoder shape: the current runtime beta
            // miscompiles after ~11 distinct dynamic shapes (verified: logits
            // collapse to token 0). Pad with EOT and read logits at the last
            // real position — causal attention means padding can't affect it.
            var decoderInput = NDArray(
                shape: [1, Self.maxTargetPositions],
                scalarType: .int32
            )
            var decoderView = decoderInput.mutableView(as: Int32.self)
            decoderView.copyElements(
                from: tokens
                    + Array(
                        repeating: Int32(endOfTextId),
                        count: Self.maxTargetPositions - tokens.count
                    )
            )

            var outputs = try await function.run(inputs: [
                "input_features": features,
                "decoder_input_ids": decoderInput,
            ])
            guard let value = outputs.remove("logits"),
                var logits = value.ndArray
            else {
                throw WhisperError.invalidFunction(
                    "Missing logits or invalid type."
                )
            }
            var logitsView = logits.mutableView(as: Float.self)

            let next = logitsView.withUnsafeMutablePointer {
                pointer,
                shape,
                strides -> Int in
                // logits: [1, maxTargetPositions, vocabSize]
                let row = pointer + (tokens.count - 1) * strides[1]
                var maxValue: Float = 0
                var maxIndex: vDSP_Length = 0
                vDSP_maxvi(row, 1, &maxValue, &maxIndex, vDSP_Length(shape[2]))
                return Int(maxIndex)
            }
            if next == endOfTextId { break }
            tokens.append(Int32(next))
        }

        return decode(tokens[promptCount...].map(Int.init))
    }

    // MARK: - Tokenizer

    private func promptTokens(language: String) throws -> [Int32] {
        guard let sot = addedTokens["<|startoftranscript|>"] else {
            throw WhisperError.missingToken("<|startoftranscript|>")
        }
        guard let lang = addedTokens["<|\(language)|>"] else {
            throw WhisperError.unknownLanguage(language)
        }
        guard let transcribe = addedTokens["<|transcribe|>"] else {
            throw WhisperError.missingToken("<|transcribe|>")
        }
        guard let noTimestamps = addedTokens["<|notimestamps|>"] else {
            throw WhisperError.missingToken("<|notimestamps|>")
        }
        return [sot, lang, transcribe, noTimestamps].map(Int32.init)
    }

    private func decode(_ tokens: [Int]) -> String {
        var bytes: [UInt8] = []
        for id in tokens {
            // Skips specials and timestamp tokens (all >= endOfTextId).
            guard id < endOfTextId, let token = idToToken[id] else { continue }
            for character in token {
                if let byte = byteDecoder[character] { bytes.append(byte) }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    // byte level decoder as specified in tokenizer.json
    private static func makeByteDecoder() -> [Character: UInt8] {
        // Inverse of GPT-2's bytes_to_unicode mapping used by vocab.json.
        var byteValues = Array(33...126) + Array(161...172) + Array(174...255)
        var codePoints = byteValues
        var offset = 0
        for byte in 0...255 where !byteValues.contains(byte) {
            byteValues.append(byte)
            codePoints.append(256 + offset)
            offset += 1
        }
        var decoder: [Character: UInt8] = [:]
        for (byte, codePoint) in zip(byteValues, codePoints) {
            decoder[Character(UnicodeScalar(UInt32(codePoint))!)] = UInt8(byte)
        }
        return decoder
    }

    // MARK: - Feature extraction (log-mel, matches WhisperFeatureExtractor)

    private func logMelSpectrogram(_ audio: [Float]) -> [Float] {
        // Pad/trim to 30 s, then reflect-pad nFFT/2 on both sides.
        let half = Self.nFFT / 2
        var padded = [Float](repeating: 0, count: Self.chunkSamples + Self.nFFT)
        let count = min(audio.count, Self.chunkSamples)
        for i in 0..<count { padded[half + i] = audio[i] }
        for i in 0..<half {
            padded[i] = padded[2 * half - i]
            padded[half + Self.chunkSamples + i] =
                padded[half + Self.chunkSamples - 2 - i]
        }

        // Windowed frames: numFrames x nFFT
        var frames = [Float](repeating: 0, count: Self.numFrames * Self.nFFT)
        padded.withUnsafeBufferPointer { buffer in
            for t in 0..<Self.numFrames {
                vDSP_vmul(
                    buffer.baseAddress! + t * Self.hopLength,
                    1,
                    hannWindow,
                    1,
                    &frames[t * Self.nFFT],
                    1,
                    vDSP_Length(Self.nFFT)
                )
            }
        }

        // Power spectrum via two GEMMs: |DFT|^2 = (frames·cos)^2 + (frames·sin)^2
        let bins = Self.numFreqBins
        var re = [Float](repeating: 0, count: Self.numFrames * bins)
        var im = re
        vDSP_mmul(
            frames,
            1,
            cosTable,
            1,
            &re,
            1,
            vDSP_Length(Self.numFrames),
            vDSP_Length(bins),
            vDSP_Length(Self.nFFT)
        )
        vDSP_mmul(
            frames,
            1,
            sinTable,
            1,
            &im,
            1,
            vDSP_Length(Self.numFrames),
            vDSP_Length(bins),
            vDSP_Length(Self.nFFT)
        )
        var power = [Float](repeating: 0, count: re.count)
        var imSquared = power
        vDSP_vsq(re, 1, &power, 1, vDSP_Length(power.count))
        vDSP_vsq(im, 1, &imSquared, 1, vDSP_Length(imSquared.count))
        vDSP_vadd(power, 1, imSquared, 1, &power, 1, vDSP_Length(power.count))

        // Mel projection: (numFrames x bins) · (bins x numMelBins)
        var mel = [Float](repeating: 0, count: Self.numFrames * Self.numMelBins)
        vDSP_mmul(
            power,
            1,
            melFilters,
            1,
            &mel,
            1,
            vDSP_Length(Self.numFrames),
            vDSP_Length(Self.numMelBins),
            vDSP_Length(bins)
        )

        // Whisper log normalization: log10(clip), floor at max-8, (x+4)/4
        var maxLog: Float = -.infinity
        for i in 0..<mel.count {
            mel[i] = log10(max(mel[i], 1e-10))
            if mel[i] > maxLog { maxLog = mel[i] }
        }
        let floorValue = maxLog - 8
        for i in 0..<mel.count {
            mel[i] = (max(mel[i], floorValue) + 4) / 4
        }

        // Transpose numFrames x numMelBins -> numMelBins x numFrames
        var transposed = [Float](repeating: 0, count: mel.count)
        vDSP_mtrans(
            mel,
            1,
            &transposed,
            1,
            vDSP_Length(Self.numMelBins),
            vDSP_Length(Self.numFrames)
        )
        return transposed
    }

    private static func makeDFTTables() -> ([Float], [Float]) {
        var cosTable = [Float](repeating: 0, count: nFFT * numFreqBins)
        var sinTable = cosTable
        for n in 0..<nFFT {
            for k in 0..<numFreqBins {
                let angle = 2 * Double.pi * Double(k) * Double(n) / Double(nFFT)
                cosTable[n * numFreqBins + k] = Float(cos(angle))
                sinTable[n * numFreqBins + k] = Float(sin(angle))
            }
        }
        return (cosTable, sinTable)
    }

    private static func makeMelFilters() -> [Float] {
        // Slaney-scale mel filterbank: num_mel_filters=128, fmin=0, fmax=8000,
        // norm="slaney" — matches transformers' WhisperFeatureExtractor.
        func hzToMel(_ hz: Double) -> Double {
            hz < 1000 ? 3 * hz / 200 : 15 + log(hz / 1000) / (log(6.4) / 27)
        }
        func melToHz(_ mel: Double) -> Double {
            mel < 15 ? 200 * mel / 3 : 1000 * exp(log(6.4) / 27 * (mel - 15))
        }
        let maxMel = hzToMel(8000)
        let filterFreqs = (0..<(numMelBins + 2)).map {
            melToHz(maxMel * Double($0) / Double(numMelBins + 1))
        }
        var filters = [Float](repeating: 0, count: numFreqBins * numMelBins)
        for m in 0..<numMelBins {
            let lower = filterFreqs[m]
            let center = filterFreqs[m + 1]
            let upper = filterFreqs[m + 2]
            let norm = 2 / (upper - lower)
            for k in 0..<numFreqBins {
                let freq = 8000 * Double(k) / Double(numFreqBins - 1)
                let weight = min(
                    (freq - lower) / (center - lower),
                    (upper - freq) / (upper - center)
                )
                if weight > 0 {
                    filters[k * numMelBins + m] = Float(weight * norm)
                }
            }
        }
        return filters
    }
}

enum AudioUtils {

    /// Load audio from a file and return the sample rate and audio data.
    static func loadAudioArray(from url: URL, sampleRate: Int? = nil) throws
        -> (Int, [Float])
    {
        let audioFile = try AVAudioFile(forReading: url)
        let format = audioFile.processingFormat
        let frameCount = AVAudioFrameCount(audioFile.length)

        guard
            let buffer = AVAudioPCMBuffer(
                pcmFormat: format,
                frameCapacity: frameCount
            )
        else {
            throw NSError(domain: "cannotCreateAudioBuffer", code: 1)

        }

        try audioFile.read(into: buffer)

        guard let floatChannelData = buffer.floatChannelData else {
            throw NSError(domain: "cannotReadFloatChannelData", code: 1)
        }

        let sourceSampleRate = Int(format.sampleRate)
        let samples = Array(
            UnsafeBufferPointer(
                start: floatChannelData[0],
                count: Int(buffer.frameLength)
            )
        )
        let targetSampleRate = sampleRate ?? sourceSampleRate

        if targetSampleRate <= 0 {
            throw NSError(domain: "invalid sample rate", code: 1)
        }

        if targetSampleRate == sourceSampleRate {
            return (sourceSampleRate, samples)
        }

        let resampled = try resampleAudio(
            samples,
            from: sourceSampleRate,
            to: targetSampleRate
        )
        return (targetSampleRate, resampled)
    }

    static func resampleAudio(
        _ samples: [Float],
        from sourceSampleRate: Int,
        to targetSampleRate: Int
    ) throws -> [Float] {
        if samples.isEmpty || sourceSampleRate == targetSampleRate {
            return samples
        }
        guard sourceSampleRate > 0 else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }
        guard targetSampleRate > 0 else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        guard
            let inputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(sourceSampleRate),
                channels: 1,
                interleaved: false
            ),
            let outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(targetSampleRate),
                channels: 1,
                interleaved: false
            )
        else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        guard
            let converter = AVAudioConverter(
                from: inputFormat,
                to: outputFormat
            )
        else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        let inputFrameCount = AVAudioFrameCount(samples.count)
        guard
            let inputBuffer = AVAudioPCMBuffer(
                pcmFormat: inputFormat,
                frameCapacity: inputFrameCount
            )
        else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }
        inputBuffer.frameLength = inputFrameCount
        samples.withUnsafeBufferPointer { ptr in
            guard let src = ptr.baseAddress else { return }
            memcpy(
                inputBuffer.floatChannelData![0],
                src,
                samples.count * MemoryLayout<Float>.size
            )
        }

        let ratio = Double(targetSampleRate) / Double(sourceSampleRate)
        let estimatedFrames = max(
            1,
            Int(ceil(Double(samples.count) * ratio)) + 64
        )
        guard
            let outputBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat,
                frameCapacity: AVAudioFrameCount(estimatedFrames)
            )
        else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        let provider = AudioConverterInputProvider(inputBuffer: inputBuffer)
        var conversionError: NSError?
        let status = converter.convert(
            to: outputBuffer,
            error: &conversionError
        ) { _, outStatus in
            if provider.consumedInput {
                outStatus.pointee = .endOfStream
                return nil
            }
            provider.consumedInput = true
            outStatus.pointee = .haveData
            return provider.inputBuffer
        }

        if let conversionError {
            _ = conversionError
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        guard
            status == .haveData || status == .endOfStream
                || status == .inputRanDry
        else {
            throw NSError(domain: "resamplingFailed", code: 1)
        }

        let outCount = Int(outputBuffer.frameLength)
        guard let outData = outputBuffer.floatChannelData?[0], outCount > 0
        else {
            return []
        }
        return Array(UnsafeBufferPointer(start: outData, count: outCount))
    }

    private final class AudioConverterInputProvider: @unchecked Sendable {
        let inputBuffer: AVAudioPCMBuffer
        var consumedInput = false

        init(inputBuffer: AVAudioPCMBuffer) {
            self.inputBuffer = inputBuffer
        }
    }
}
