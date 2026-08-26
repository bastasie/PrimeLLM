package com.bastasie.lamm;

import android.app.Activity;
import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private EditText problem;
    private Button generate;
    private TextView output;
    private TextView status;
    private LammEngine engine;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        setContentView(R.layout.activity_main);
        problem = findViewById(R.id.problem);
        generate = findViewById(R.id.generate);
        output = findViewById(R.id.output);
        status = findViewById(R.id.status);
        problem.setText("Solve 2x + 3 = 7");
        generate.setEnabled(false);

        worker.execute(() -> {
            try {
                engine = new LammEngine(getAssets().open("model.json"));
                runOnUiThread(() -> {
                    status.setText("LAMM-Basta-Analytical-v1.0 • local model • vocab 164 • d=24 • 8 heads");
                    generate.setEnabled(true);
                });
            } catch (Exception ex) {
                runOnUiThread(() -> status.setText("Model load error: " + ex));
            }
        });

        generate.setOnClickListener(v -> {
            final String p = problem.getText().toString();
            if (p.trim().isEmpty() || engine == null) return;
            generate.setEnabled(false);
            output.setText("Generating…");
            worker.execute(() -> {
                try {
                    String answer = engine.generate(p, 160);
                    runOnUiThread(() -> {
                        output.setText(answer);
                        generate.setEnabled(true);
                    });
                } catch (Exception ex) {
                    runOnUiThread(() -> {
                        output.setText("Generation error:\n" + ex);
                        generate.setEnabled(true);
                    });
                }
            });
        });
    }

    @Override protected void onDestroy() {
        worker.shutdownNow();
        super.onDestroy();
    }

    static final class LammEngine {
        final int d = 24, heads = 8, headDim = 3, vocab = 164;
        float[][] E, Wq, Wk, Wv, W1, W2, Wout;
        float[] b1, b2, bout;
        float[][][] domainReal, domainImag;
        String[] domainNames;
        Map<Character,Integer> vocabMap = new HashMap<>();
        Map<Integer,String> invVocab = new HashMap<>();
        int PAD, UNK, BOS, EOS;

        LammEngine(InputStream input) throws Exception {
            String json = readAll(input);
            JSONObject root = new JSONObject(json);
            JSONObject vv = root.getJSONObject("vocabulary");
            for (String key : vv.keySet()) {
                if (key.length() == 1) vocabMap.put(key.charAt(0), vv.getInt(key));
            }
            JSONObject iv = root.getJSONObject("inverse_vocabulary");
            for (String key : iv.keySet()) invVocab.put(Integer.parseInt(key), iv.getString(key));
            PAD = vv.getInt("<PAD>"); BOS = vv.getInt("<BOS>"); EOS = vv.getInt("<EOS>"); UNK = vv.getInt("<UNK>");

            JSONObject w = root.getJSONObject("weights");
            E = matrix(w.getJSONArray("E")); Wq = matrix(w.getJSONArray("W_q")); Wk = matrix(w.getJSONArray("W_k"));
            Wv = matrix(w.getJSONArray("W_v")); W1 = matrix(w.getJSONArray("W1")); W2 = matrix(w.getJSONArray("W2"));
            Wout = matrix(w.getJSONArray("W_out")); b1 = vector(w.getJSONArray("b1")); b2 = vector(w.getJSONArray("b2")); bout = vector(w.getJSONArray("b_out"));

            JSONObject banks = root.getJSONObject("domain_memory_banks");
            domainNames = new String[banks.length()];
            domainReal = new float[banks.length()][][];
            domainImag = new float[banks.length()][][];
            int i=0;
            for (String name : banks.keySet()) {
                domainNames[i] = name;
                JSONObject bank = banks.getJSONObject(name);
                domainReal[i] = matrix(bank.getJSONArray("Vc_real"));
                domainImag[i] = matrix(bank.getJSONArray("Vc_imag"));
                i++;
            }
        }

        String generate(String prompt, int maxNew) {
            List<Integer> ids = encode(prompt);
            StringBuilder generated = new StringBuilder();
            for (int step=0; step<maxNew; step++) {
                float[] logits = forward(ids);
                logits[PAD] = -Float.MAX_VALUE;
                logits[BOS] = -Float.MAX_VALUE;
                int next = argmax(logits);
                if (next == EOS) break;
                ids.add(next);
                if (next != UNK) generated.append(invVocab.getOrDefault(next, "<UNK>"));
            }
            return generated.toString();
        }

        List<Integer> encode(String text) {
            ArrayList<Integer> ids = new ArrayList<>();
            ids.add(BOS);
            for (int i=0;i<text.length();i++) ids.add(vocabMap.getOrDefault(text.charAt(i), UNK));
            return ids;
        }

        float[] forward(List<Integer> ids) {
            int T = ids.size();
            float[][] H = new float[T][d];
            for(int t=0;t<T;t++) System.arraycopy(E[Math.min(Math.max(ids.get(t),0),vocab-1)],0,H[t],0,d);

            float[] hidden = H[T-1];
            float bestSim = -Float.MAX_VALUE; int best = 0;
            for(int k=0;k<domainNames.length;k++){
                float[] mean = rowMean(domainReal[k]);
                float dot=dot(mean,hidden), denom=(float)(norm(mean)*norm(hidden)+1e-12);
                float sim=dot/denom; if(sim>bestSim){bestSim=sim;best=k;}
            }
            float[] dc = new float[d];
            for(int i=0;i<d;i++){
                float s=0; for(int r=0;r<d;r++) s += domainReal[best][r][i] + 0.25f*domainImag[best][r][i];
                dc[i]=s/d;
            }
            for(int t=0;t<T;t++) for(int j=0;j<d;j++) H[t][j]+=0.015f*dc[j];

            float[][] Q=matmul(H,Wq), K=matmul(H,Wk), V=matmul(H,Wv), out=copy(H);
            for(int h=0;h<heads;h++){
                int s=h*headDim, e=s+headDim;
                for(int i=0;i<T;i++){
                    float[] scores=new float[i+1];
                    float max=-Float.MAX_VALUE;
                    for(int j=0;j<=i;j++){
                        float sc=0; for(int c=s;c<e;c++) sc += Q[i][c]*K[j][c];
                        sc /= Math.sqrt(headDim); scores[j]=sc; if(sc>max)max=sc;
                    }
                    float sum=0; for(int j=0;j<=i;j++){scores[j]=(float)Math.exp(scores[j]-max);sum+=scores[j];}
                    float factor=(float)(1.0/Math.sqrt(heads));
                    for(int c=s;c<e;c++){
                        float val=0; for(int j=0;j<=i;j++) val += (scores[j]/sum)*V[j][c];
                        out[i][c]+=factor*val;
                    }
                }
            }

            float[][] residual=out;
            float[][] tmp=addBias(matmul(out,W1),b1);
            for(int i=0;i<T;i++) for(int j=0;j<d;j++) tmp[i][j]=Math.max(0,tmp[i][j]);
            float[][] ff=addBias(matmul(tmp,W2),b2);
            float[] last=new float[d]; for(int j=0;j<d;j++) last[j]=residual[T-1][j]+ff[T-1][j];
            return addBiasVec(matvec(last,Wout),bout);
        }

        static float[][] matrix(JSONArray a) throws Exception { int r=a.length(), c=a.getJSONArray(0).length(); float[][] m=new float[r][c]; for(int i=0;i<r;i++){JSONArray row=a.getJSONArray(i);for(int j=0;j<c;j++)m[i][j]=(float)row.getDouble(j);}return m; }
        static float[] vector(JSONArray a) throws Exception { float[] v=new float[a.length()]; for(int i=0;i<v.length;i++)v[i]=(float)a.getDouble(i); return v; }
        static float[][] matmul(float[][] A,float[][] B){int r=A.length,k=B.length,c=B[0].length;float[][] C=new float[r][c];for(int i=0;i<r;i++)for(int x=0;x<k;x++){float av=A[i][x];for(int j=0;j<c;j++)C[i][j]+=av*B[x][j];}return C;}
        static float[] matvec(float[] x,float[][] M){int c=M[0].length;float[] y=new float[c];for(int i=0;i<M.length;i++){float xv=x[i];for(int j=0;j<c;j++)y[j]+=xv*M[i][j];}return y;}
        static float[][] addBias(float[][] A,float[] b){for(int i=0;i<A.length;i++)for(int j=0;j<A[i].length;j++)A[i][j]+=b[j];return A;}
        static float[] addBiasVec(float[] A,float[] b){for(int i=0;i<A.length;i++)A[i]+=b[i];return A;}
        static float[][] copy(float[][] A){float[][] B=new float[A.length][];for(int i=0;i<A.length;i++)B[i]=A[i].clone();return B;}
        static float[] rowMean(float[][] A){float[] m=new float[A[0].length];for(float[] r:A)for(int j=0;j<m.length;j++)m[j]+=r[j];for(int j=0;j<m.length;j++)m[j]/=A.length;return m;}
        static double dot(float[] a,float[] b){double s=0;for(int i=0;i<a.length;i++)s+=a[i]*b[i];return s;}
        static double norm(float[] a){double s=0;for(float x:a)s+=x*x;return Math.sqrt(s);}
        static int argmax(float[] a){int bi=0;float bv=a[0];for(int i=1;i<a.length;i++)if(a[i]>bv){bv=a[i];bi=i;}return bi;}
        static String readAll(InputStream in)throws Exception{byte[] buf=new byte[8192];int n;java.io.ByteArrayOutputStream out=new java.io.ByteArrayOutputStream();while((n=in.read(buf))!=-1)out.write(buf,0,n);return out.toString(StandardCharsets.UTF_8.name());}
    }
}
