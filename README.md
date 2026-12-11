
import java.io.*;
import java.util.*;

public class Main{
    static void push(List<List<Integer>> q,int t,int id){
        if(q.get(t)==null)
            q.set(t,new ArrayList<>());
        q.get(t).add(id);
    }

    public static void main(String[] args)throws IOException{
        BufferedReader br=new BufferedReader(new InputStreamReader(System.in));
        StringTokenizer st=new StringTokenizer(br.readLine());

        int n=Integer.parseInt(st.nextToken());
        int m=Integer.parseInt(st.nextToken());
        int b=Integer.parseInt(st.nextToken());
        int k=Integer.parseInt(st.nextToken());

        char[][] g=new char[n][m];
        int start=0;

        for(int i=0;i<n;i++){
            String s=br.readLine();
            while(s!=null&&s.trim().isEmpty())
                s=br.readLine();
            g[i]=s.trim().toCharArray();
            for(int j=0;j<m;j++)
                if(g[i][j]=='S')
                    start=i*m+j;
        }

        int inf=1000000000;
        int masks=1<<k;
        int oxy=b+1;
        int size=n*m*oxy;
        int limit=3*size*masks;
        int dist[][]=new int[masks][size];

        for(int[] row:dist)
            Arrays.fill(row,inf);

        List<List<Integer>> q=new ArrayList<>();
        for(int i=0;i<=limit;i++)
            q.add(null);
        dist[0][start*oxy+b]=0;
        int[] dr={-1,1,0,0};
        int[] dc={0,0,-1,1};
        int ans=inf;
        for(int mask=0;mask<masks;mask++){
            int[] d=dist[mask];
            for(int i=0;i<size;i++)
                if(d[i]<ans)
                    push(q,d[i],i);
            for(int t=0;t<=limit&&t<ans;t++){
                List<Integer> cur=q.get(t);
                if(cur==null)
                    continue;
                for(int id:cur){
                    if(d[id]!=t)
                        continue;
                    int cell=id/oxy;
                    int o=id%oxy;
                    int r=cell/m;
                    int c=cell%m;
                    for(int z=0;z<4;z++){
                        int nr=r+dr[z];
                        int nc=c+dc[z];
                        if(nr<0||nc<0||nr>=n||nc>=m)
                            continue;
                        char ch=g[nr][nc];
                        if(ch=='#')
                            continue;
                        int cost=1;
                        int no=o;
                        int nm=mask;

                        if(ch=='M')
                            cost=3;
                        else if(ch=='F'){
                            if(o==0)
                                continue;
                            cost=2;
                            no--;
                        }
                        else if(ch=='O')
                            no=b;
                        else if(ch>='a'&&ch<'a'+k)
                            nm|=1<<(ch-'a');
                        else if(ch>='A'&&ch<'A'+k){
                            if((mask&(1<<(ch-'A')))==0)
                                continue;
                        }
                        else if(ch=='X'){
                            ans=Math.min(ans,t+1);
                            continue;
                        }
                        int ni=(nr*m+nc)*oxy+no;
                        int nd=t+cost;
                        if(nd<dist[nm][ni]){
                            dist[nm][ni]=nd;
                            if(nm==mask)
                                push(q,nd,ni);
                        }
                    }
                }
                q.set(t,null);
            }
            for(int t=0;t<=limit;t++)
                q.set(t,null);
        }

        System.out.print(ans==inf?-1:ans);
    }
}
